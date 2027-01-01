# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# Tests for the smooth-transition autoregression (STAR / LSTR1 / LSTR2 / ESTR)
# module (EV-06 / #414): NLS estimation, the Luukkonen–Saikkonen–Teräsvirta
# (1988) LM3 linearity test, and Teräsvirta's (1994) selection sequence.
#
# Oracle discipline
# -----------------
# The issue names R `tsDyn::lstar(y, m=p, thDelay=d)` as the cross-implementation
# oracle. tsDyn is NOT installed in this environment (verified: R's
# requireNamespace("tsDyn") returns FALSE), so no reference numerics are
# fabricated. Primary validation is analytic-property based, exactly as the spec's
# oracle_strategy prescribes:
#   (1) RECOVERY — on a fixed-seed LSTR1 DGP the estimator recovers (φ₁, φ₂, c)
#       within a stated tolerance and the fitted transition weights track the true
#       G (correlation > 0.99). Because γ is reported on the dimension-free scale
#       (γ/σ̂_s), the *unscaled* slope γ̂/σ̂_s recovers the DGP slope.
#   (2) LARGE-γ NESTING — a near-step (very large γ) LSTR1 DGP collapses G to the
#       indicator, so the STAR regime split (G > 0.5) matches the EV-05
#       `estimate_setar` split, and γ̂ blows up while ĉ ≈ the SETAR threshold.
#   (3) LINEARITY-TEST SIZE/POWER — on a linear-AR null the LM3 χ²/F rejection
#       rate ≈ nominal within a seeded Monte-Carlo band; on the LSTR1 DGP it
#       rejects (power).
# The exact tsDyn call is recorded below for a future in-env oracle:
#   R> library(tsDyn); set.seed(...); fit <- lstar(y, m = 1, thDelay = 1)
#   R> coef(fit)   # const.L, phiL.1 (low regime); const.H, phiH.1 (high regime); gamma; th

using Test
using MacroEconometricModels
using StatsAPI
using Random
using Statistics
using LinearAlgebra
using DelimitedFiles
import ForwardDiff

# -----------------------------------------------------------------------------
# Fixed-seed DGPs
# -----------------------------------------------------------------------------

"""Simulate an LSTR1 STAR(1): logistic transition on y_{t-1} with location `c`."""
function _sim_lstar(; n::Int, gamma::Float64=8.0, c::Float64=0.0,
                    phi1=(0.5, 0.6), phi2=(-0.4, -0.3), sigma::Float64=0.3,
                    seed::Int=20240716)
    # The n=1200, gamma=15 parameter-recovery DGP is pinned to a committed fixture
    # (test/gen_ev_fixtures.jl) because MersenneTwister is not stable across Julia
    # versions and the recovery tolerances are realization-specific. Other
    # (n, gamma, seed) configurations stay RNG-driven.
    if n == 1200 && gamma == 15.0 && c == 0.0 && phi1 == (0.5, 0.6) &&
       phi2 == (-0.4, -0.3) && sigma == 0.3 && seed == 20240716
        f = joinpath(TEST_ROOT, "fixtures_data", "timeseries", "star_lstar_1200.csv")
        return vec(readdlm(f, ',', Float64))
    end
    rng = Xoshiro(seed)
    y = zeros(n)
    for t in 2:n
        s = y[t-1]
        G = 1 / (1 + exp(-gamma * (s - c)))
        y[t] = (phi1[1] + phi1[2] * y[t-1]) * (1 - G) +
               (phi2[1] + phi2[2] * y[t-1]) * G + sigma * randn(rng)
    end
    return y
end

"""Simulate a near-step SETAR(2;1,1) as the large-γ limit of LSTR1."""
function _sim_sharp_setar(; n::Int, gamma::Float64=0.2, seed::Int=7)
    rng = Xoshiro(seed)
    y = zeros(n)
    for t in 2:n
        y[t] = y[t-1] <= gamma ? (0.5 + 0.5 * y[t-1] + 0.3 * randn(rng)) :
                                 (-0.4 - 0.3 * y[t-1] + 0.3 * randn(rng))
    end
    return y
end

"""Simulate a linear AR(1) (the linearity-test null)."""
function _sim_ar1_star(; n::Int, phi::Float64=0.5, sigma::Float64=1.0, seed::Int=1)
    rng = Xoshiro(seed)
    y = zeros(n)
    for t in 2:n
        y[t] = phi * y[t-1] + sigma * randn(rng)
    end
    return y
end

@testset "STAR (EV-06)" begin

    # -------------------------------------------------------------------------
    @testset "Transition functions G(s;γ,c) shape properties" begin
        s = collect(range(-3.0, 3.0, length=61))
        σs = std(s)
        # LSTR1: monotone increasing, in (0,1), G(c)=0.5.
        G1 = MacroEconometricModels._star_transition(s, 5.0, [0.0], σs, :lstr1)
        @test all(0 .< G1 .< 1)
        @test issorted(G1)
        @test G1[31] ≈ 0.5 atol = 1e-8          # s[31] = 0.0 = c
        # ESTR: in [0,1), symmetric about c, minimum (0) at s=c.
        Ge = MacroEconometricModels._star_transition(s, 5.0, [0.0], σs, :estr)
        @test all(0 .<= Ge .< 1)
        @test Ge[31] ≈ 0.0 atol = 1e-10
        @test Ge[31] == minimum(Ge)
        @test Ge ≈ reverse(Ge) atol = 1e-8      # symmetry about c = 0
        # LSTR2: in (0,1), U-shaped weight (high in the tails, low between c₁,c₂).
        G2 = MacroEconometricModels._star_transition(s, 5.0, [-1.0, 1.0], σs, :lstr2)
        @test all(0 .< G2 .< 1)
        @test G2[1] > G2[31] && G2[end] > G2[31]
    end

    # -------------------------------------------------------------------------
    @testset "Parameter recovery on a fixed-seed LSTR1 DGP" begin
        y = _sim_lstar(n=1200, gamma=15.0, c=0.0, seed=20240716)
        m = estimate_star(y, 1; d=1, type=:lstr1)

        @test m isa STARModel{Float64}
        @test m.trans_type == :lstr1
        @test m.converged
        # φ recovery (true φ₁=[0.5,0.6], φ₂=[-0.4,-0.3]).
        @test isapprox(m.phi1, [0.5, 0.6]; atol=0.1)
        @test isapprox(m.phi2, [-0.4, -0.3]; atol=0.15)
        # Location recovery (true c = 0).
        @test isapprox(m.c[1], 0.0; atol=0.1)
        # Dimension-free slope: γ̂/σ̂_s recovers the DGP slope 15 (loose — γ is
        # notoriously imprecise; require the same order of magnitude and γ̂>0).
        @test m.gamma > 0
        @test 5.0 < m.gamma / m.sigma_s < 40.0
        # Fitted transition tracks the true G.
        Gtrue = [1 / (1 + exp(-15.0 * yl)) for yl in y[1:end-1]]
        @test cor(m.G, Gtrue) > 0.99
        # SEs are finite and positive.
        # T159: kept — positivity is the pin (already strong); cor > 0.99 above guards fit.
        @test all(isfinite, m.se_phi1) && all(m.se_phi1 .> 0)
        @test all(isfinite, m.se_phi2) && all(m.se_phi2 .> 0)
        @test isfinite(m.se_gamma) && m.se_gamma > 0  # T159: (see above)
        @test all(isfinite, m.se_c)
        @test all(m.se_c .> 0)  # T159: threshold SEs, mirroring the phi/gamma positivity pins
    end

    # -------------------------------------------------------------------------
    @testset "Large-γ nesting: STAR → SETAR indicator" begin
        y = _sim_sharp_setar(n=600, gamma=0.2, seed=7)
        m = estimate_star(y, 1; d=1, type=:lstr1)
        st = estimate_setar(y, 1; d=1, linearity=false)

        # Both use the effective sample t = 2:n (p=1, d=1), s_t = y_{t-1}.
        star_reg = m.G .> 0.5
        setar_reg = y[1:end-1] .> st.gamma
        agreement = mean(star_reg .== setar_reg[1:length(star_reg)])
        @test agreement > 0.95
        # γ̂ collapses toward a step; ĉ ≈ the SETAR threshold.
        @test m.gamma > 20.0
        @test isapprox(m.c[1], st.gamma; atol=0.1)
    end

    # -------------------------------------------------------------------------
    @testset "test_star_linearity — size and power" begin
        # Power: rejects on the LSTR1 DGP.
        y = _sim_lstar(n=400, gamma=8.0, seed=101)
        lt = test_star_linearity(y, 1; d=1)
        @test lt isa STARLinearityTest
        @test lt isa StatsAPI.HypothesisTest
        @test lt.df == 3                        # 3p = 3 for p=1
        @test lt.stat > 0 && lt.fstat > 0
        @test 0 <= lt.pvalue <= 1 && 0 <= lt.fpvalue <= 1
        @test lt.pvalue < 0.01                  # strong rejection
        @test lt.fpvalue < 0.01

        # Size: Monte-Carlo rejection rate on the linear-AR null ≈ nominal 0.05.
        R = 400
        rej_chi = 0
        rej_f = 0
        for r in 1:R
            yy = _sim_ar1_star(n=300, phi=0.5, seed=1000 + r)
            ltr = test_star_linearity(yy, 1; d=1)
            ltr.pvalue < 0.05 && (rej_chi += 1)
            ltr.fpvalue < 0.05 && (rej_f += 1)
        end
        # Seeded MC band around 0.05 (χ² slightly liberal in small samples; F better).
        @test 0.02 <= rej_chi / R <= 0.10
        @test 0.02 <= rej_f / R <= 0.10

        # Power over a seeded MC on the LSTR1 DGP is essentially 1.
        pw = 0
        for r in 1:150
            yy = _sim_lstar(n=250, gamma=8.0, seed=2000 + r)
            test_star_linearity(yy, 1; d=1).pvalue < 0.05 && (pw += 1)
        end
        @test pw / 150 > 0.9
    end

    # -------------------------------------------------------------------------
    @testset "Teräsvirta (1994) selection sequence (type=:auto)" begin
        y = _sim_lstar(n=600, gamma=8.0, seed=303)
        m = estimate_star(y, 1; type=:auto)
        @test m.trans_type in (:lstr1, :estr, :lstr2)
        @test m.sel_pvalues !== nothing
        @test length(m.sel_pvalues) == 3
        @test all(p -> 0 <= p <= 1, m.sel_pvalues)
        # An asymmetric logistic DGP selects LSTR1.
        @test m.trans_type == :lstr1
        # A fixed type does not run selection.
        mfix = estimate_star(y, 1; type=:estr)
        @test mfix.trans_type == :estr
        @test mfix.sel_pvalues === nothing
    end

    # -------------------------------------------------------------------------
    @testset "ESTR estimation runs end-to-end" begin
        # Symmetric (exponential-transition) DGP: extreme |y_{t-1}| in one regime.
        rng = Xoshiro(55)
        n = 500
        y = zeros(n)
        for t in 2:n
            G = 1 - exp(-3.0 * (y[t-1])^2)
            y[t] = (0.6 * y[t-1]) * (1 - G) + (-0.5 * y[t-1]) * G + 0.3 * randn(rng)
        end
        m = estimate_star(y, 1; type=:estr)
        @test m.trans_type == :estr
        @test length(m.c) == 1
        @test all(0 .<= m.G .< 1)
        # T159: kept — positivity is the pin for SSR (already strong).
        @test isfinite(m.ssr) && m.ssr > 0
    end

    # -------------------------------------------------------------------------
    @testset "Display, refs, StatsAPI, and plotting" begin
        y = _sim_lstar(n=400, gamma=8.0, seed=77)
        m = estimate_star(y, 1; type=:lstr1)

        buf = IOBuffer()
        report(buf, m)
        str = String(take!(buf))
        @test occursin("STAR", str)
        @test occursin("Transition", str)
        @test occursin("LM3", str)

        # refs render both STAR references.
        rbuf = IOBuffer()
        refs(rbuf, m)
        rstr = String(take!(rbuf))
        @test occursin("Teräsvirta", rstr)
        @test occursin("Luukkonen", rstr)

        # StatsAPI (incl. M-01 full vcov & stderror, D6 dof/+1 for σ²)
        @test MacroEconometricModels.StatsAPI.nobs(m) == m.n
        @test length(MacroEconometricModels.StatsAPI.residuals(m)) == m.n
        @test length(MacroEconometricModels.StatsAPI.coef(m)) == 2 * m.k + 1 + length(m.c)
        @test MacroEconometricModels.StatsAPI.dof(m) == 2 * m.k + 2 + length(m.c)
        @test m.aic ≈ -2 * MacroEconometricModels.StatsAPI.loglikelihood(m) +
                      2 * MacroEconometricModels.StatsAPI.dof(m) atol=1e-10
        se = stderror(m)
        V = vcov(m)
        @test length(se) == length(coef(m))
        @test se ≈ vcat(m.se_phi1, m.se_phi2, m.se_gamma, m.se_c) atol=1e-12
        @test size(V) == (length(coef(m)), length(coef(m)))
        @test V ≈ V' atol=1e-10
        @test sqrt.(diag(V)) ≈ se rtol=1e-8

        # plot_result dispatch: both views build a PlotOutput.
        p1 = plot_result(m; view=:transition)
        p2 = plot_result(m; view=:weights)
        @test p1 isa MacroEconometricModels.PlotOutput
        @test p2 isa MacroEconometricModels.PlotOutput
        @test_throws ArgumentError plot_result(m; view=:nope)
    end

    # -------------------------------------------------------------------------
    @testset "Forecast" begin
        y = _sim_lstar(n=400, gamma=8.0, seed=88)
        m = estimate_star(y, 1; type=:lstr1)
        f = forecast(m, 8; n_sim=500, conf_level=0.90)
        @test f isa STARForecast{Float64}
        @test length(f.forecast) == 8
        @test length(f.ci_lower) == 8 && length(f.ci_upper) == 8
        @test all(f.ci_lower .<= f.forecast .<= f.ci_upper)
        @test all(f.se .>= 0)
        @test f.conf_level == 0.90
        # Display.
        buf = IOBuffer(); report(buf, f)
        @test occursin("Forecast", String(take!(buf)))
    end

    # -------------------------------------------------------------------------
    @testset "External transition variable" begin
        rng = Xoshiro(9)
        n = 400
        sx = randn(rng, n)               # exogenous transition variable
        y = zeros(n)
        for t in 2:n
            G = 1 / (1 + exp(-6.0 * sx[t]))
            y[t] = (0.5 + 0.4 * y[t-1]) * (1 - G) +
                   (-0.3 - 0.2 * y[t-1]) * G + 0.3 * randn(rng)
        end
        m = estimate_star(y, 1; s=sx, type=:lstr1)
        @test m.sname == "s"
        @test m.n == n - 1               # m0 = p = 1
        @test length(m.s) == m.n
        # A self-exciting forecast is undefined for an external s.
        @test_throws ArgumentError forecast(m, 4)
    end

    # -------------------------------------------------------------------------
    # Wave 3 regressions: H-12 (intercept interactions for external s / d > p)
    # and M-09 (LSTR2 canonical c[1] <= c[2])
    # -------------------------------------------------------------------------
    @testset "Wave 3 regressions (H-12, M-09): LM3 intercept terms & LSTR2 ordering" begin
        # H-12 (a): pure intercept-switching STAR with external s (identical AR slope 0.4)
        rng = Xoshiro(202612)
        n = 400
        sx = randn(rng, n)
        y_ext = zeros(n)
        for t in 2:n
            G = 1.0 / (1.0 + exp(-8.0 * sx[t]))
            y_ext[t] = (0.0 + 4.0 * G) + 0.4 * y_ext[t - 1] + 0.3 * randn(rng)
        end
        lt_ext = test_star_linearity(y_ext, 1; s=sx)
        @test lt_ext.df == 6            # 3*(p + 1) includes intercept × (s, s², s³)
        @test lt_ext.pvalue < 0.001
        @test lt_ext.fpvalue < 0.001

        # H-12 (b): self-exciting d > p (p=1, d=2) pure intercept switch
        rng = Xoshiro(202613)
        y_dp = zeros(n)
        for t in 3:n
            G = 1.0 / (1.0 + exp(-6.0 * y_dp[t - 2]))
            y_dp[t] = (-1.5 + 3.0 * G) + 0.3 * y_dp[t - 1] + 0.3 * randn(rng)
        end
        lt_dp = test_star_linearity(y_dp, 1; d=2)
        @test lt_dp.df == 6             # 3*(p + 1) when d > p
        @test lt_dp.pvalue < 0.001

        # H-12 (c): null size with external s on linear AR(1) (no over-rejection)
        rej = 0
        R_mc = 100
        for r in 1:R_mc
            rng = Xoshiro(203000 + r)
            s_null = randn(rng, 250)
            y_null = _sim_ar1_star(n=250, phi=0.4, seed=204000 + r)
            test_star_linearity(y_null, 1; s=s_null).fpvalue < 0.05 && (rej += 1)
        end
        @test 0.0 <= rej / R_mc <= 0.14

        # M-09: LSTR2 returns canonically ordered c[1] <= c[2]
        rng = Xoshiro(202614)
        y_l2 = zeros(500)
        for t in 2:500
            G = 1.0 / (1.0 + exp(-4.0 * (y_l2[t - 1] + 0.8) * (y_l2[t - 1] - 0.8)))
            y_l2[t] = (0.2 + 0.6 * y_l2[t - 1]) * (1 - G) + (-0.2 - 0.3 * y_l2[t - 1]) * G + 0.3 * randn(rng)
        end
        m_l2 = estimate_star(y_l2, 1; type=:lstr2)
        @test length(m_l2.c) == 2
        @test m_l2.c[1] <= m_l2.c[2]
        @test all(isfinite, stderror(m_l2))
    end

    # -------------------------------------------------------------------------
    @testset "Argument validation" begin
        y = _sim_lstar(n=200, seed=5)
        @test_throws ArgumentError estimate_star(y, 0)               # p < 1
        @test_throws ArgumentError estimate_star(y, 1; d=0)          # d < 1
        @test_throws ArgumentError estimate_star(y, 1; type=:bogus)  # bad type
        @test_throws DimensionMismatch estimate_star(y, 1; s=randn(Xoshiro(295), 10))  # s length
        @test_throws ArgumentError estimate_star(fill(1.0, 100), 1)  # zero-variance s
        @test_throws ArgumentError test_star_linearity(y, 0)
    end

    @testset "RPT-03 Nonlinear display, _yesno booleans, and dates propagation" begin
        rng = Xoshiro(9734)
        y = _sim_lstar(n=200, seed=5)
        dates_vec = ["$(1970 + div(t - 1, 4))Q$(mod1(t, 4))" for t in 1:length(y)]
        ts = TimeSeriesData(y; varname="y", dates=dates_vec)

        ms = estimate_star(ts, 1; type=:lstr1)
        @test ms.dates == dates_vec[2:end]
        s_star = sprint(show, ms)
        @test occursin("Sample (adjusted)", s_star)
        @test occursin("1970Q2 – 2019Q4", s_star)
        @test occursin(r"\bYes\b|\bNo\b", s_star)
        @test !occursin(r"\b(true|false)\b", s_star)

        mt = estimate_setar(ts, 1)
        @test mt.dates == dates_vec[2:end]
        @test occursin("1970Q2 – 2019Q4", sprint(show, mt))

        mms = estimate_ms_ar(ts, 1)
        @test mms.dates == dates_vec[2:end]
        s_ms = sprint(show, mms)
        @test occursin("1970Q2 – 2019Q4", s_ms)
        @test !occursin(r"\b(true|false)\b", s_ms)

        f_ms = forecast(mms, 4; n_sim=40, rng=rng)
        @test occursin("Std.Err.", sprint(show, f_ms))
        f_st = forecast(ms, 4; n_sim=40, rng=rng)
        @test occursin("68% Lower", sprint(show, f_st))
        f_th = forecast(mt, 4; n_sim=40, rng=rng)
        @test occursin("68% Lower", sprint(show, f_th))
    end

    @testset "Wave 4B F5, G6, D6 & ADR-02: STAR guards, d>p forecast, LM3 df & joint vcov" begin
        rng = Xoshiro(20413)
        y_st = _sim_lstar(n=200, gamma=6.0, seed=43)
        # G6: d > p retains max(p, d) history so forecast never throws BoundsError
        m_dp = estimate_star(y_st, 1; d=5, type=:lstr1)
        @test length(m_dp.y_history) == 5
        fc_dp = forecast(m_dp, 4; n_sim=50, rng=Xoshiro(20414))
        @test length(fc_dp.forecast) == 4 && all(isfinite, fc_dp.forecast)

        # G6: underdetermined LM3 throws ArgumentError (n_eff <= k_full)
        @test_throws ArgumentError test_star_linearity(randn(rng, 10), 3)
        @test_throws ArgumentError estimate_star(randn(rng, 10), 3; type=:auto)

        # F5: NaN / Inf rejected in estimate_star and test_star_linearity
        y_nan = copy(y_st); y_nan[8] = NaN
        s_inf = randn(rng, length(y_st)); s_inf[4] = Inf
        @test_throws DataValidationError estimate_star(y_nan, 1; type=:lstr1)
        @test_throws DataValidationError estimate_star(y_st, 1; s=s_inf, type=:lstr1)
        @test_throws DataValidationError test_star_linearity(y_nan, 1)
        @test_throws DataValidationError test_star_linearity(y_st, 1; s=s_inf)

        # ADR-02 helper: full Gauss-Newton joint covariance matches stderror with non-zero off-diagonals
        V_gn = MacroEconometricModels._star_vcov(m_dp)
        n_par = length(coef(m_dp))
        @test size(V_gn) == (n_par, n_par)
        @test V_gn ≈ V_gn' atol=1e-10
        @test sqrt.(diag(V_gn)) ≈ stderror(m_dp) rtol=1e-8
        @test maximum(abs, V_gn - Diagonal(diag(V_gn))) > 0.0
    end

    @testset "v2.2.2 regression: EMP-063 overflow-safe ForwardDiff _star_transition" begin
        s_grid = [-2.0, -0.5, 0.0, 0.5, 2.0]
        # :lstr1 at gamma = 1000.0 (previously [NaN, NaN] gradient)
        g_l1 = ForwardDiff.gradient(
            th -> sum(MacroEconometricModels._star_transition(s_grid, th[1], [th[2]], 1.0, :lstr1)),
            [1000.0, 0.0])
        @test all(isfinite, g_l1)
        @test g_l1[1] ≈ 0.0 atol=1e-12
        @test g_l1[2] ≈ -250.0 rtol=1e-10
        # Deep tails (no s == c) have exact zero gradient and [0, 1] primal limits
        s_tail = [-5.0, 5.0]
        v_tail = MacroEconometricModels._star_transition(s_tail, 1000.0, [0.0], 1.0, :lstr1)
        @test v_tail ≈ [0.0, 1.0] atol=1e-12
        g_tail = ForwardDiff.gradient(
            th -> sum(MacroEconometricModels._star_transition(s_tail, th[1], [th[2]], 1.0, :lstr1)),
            [1000.0, 0.0])
        @test all(isfinite, g_tail)
        @test g_tail ≈ [0.0, 0.0] atol=1e-12
        # :lstr2 and :estr at gamma = 1000.0
        g_l2 = ForwardDiff.gradient(
            th -> sum(MacroEconometricModels._star_transition(s_tail, th[1], [th[2], th[3]], 1.0, :lstr2)),
            [1000.0, -1.0, 1.0])
        @test all(isfinite, g_l2)
        g_es = ForwardDiff.gradient(
            th -> sum(MacroEconometricModels._star_transition(s_tail, th[1], [th[2]], 1.0, :estr)),
            [1000.0, 0.0])
        @test all(isfinite, g_es)
    end

    @testset "Issue #1169: STAR forecast centering & Stine DoF rescaling" begin
        # Pillar 1: LSTR1(p=2, k=3, nc=1, npar=8) pool variance matches centered SSR/(n-npar)
        rng = Xoshiro(116931)
        y_st = zeros(60)
        for t in 3:60
            G = 1.0 / (1.0 + exp(-6.0 * y_st[t - 1]))
            y_st[t] = (0.4 + 0.5 * y_st[t - 1] - 0.1 * y_st[t - 2]) * (1 - G) +
                      (-0.4 - 0.2 * y_st[t - 1] + 0.1 * y_st[t - 2]) * G + 0.5 * randn(rng)
        end
        m_l1 = estimate_star(y_st, 2; d=1, type=:lstr1, n_gamma=10, n_c=10, max_iter=300)
        npar1 = 2 * m_l1.k + 1 + length(m_l1.c)
        @test npar1 == 8
        pool1 = MacroEconometricModels._bootstrap_residual_pool(m_l1.residuals, npar1;
                                                                center=true, dof_adjust=true)
        rc1 = m_l1.residuals .- mean(m_l1.residuals)
        @test abs(mean(pool1)) < 1e-12
        @test mean(abs2, pool1) ≈ sum(abs2, rc1) / (m_l1.n - npar1) rtol=1e-12

        # 1-step simulated forecast SE tracks DoF-corrected pool SD (pre-fix was sqrt(50/58)=0.9285)
        f_l1 = forecast(m_l1, 1; n_sim=8000, conf_level=0.90, rng=Xoshiro(116932))
        @test f_l1.se[1] ≈ sqrt(mean(abs2, pool1)) rtol=0.04
        # Centering check: 1-step forecast mean matches zero-shock conditional expectation
        G_last = MacroEconometricModels._star_transition([m_l1.y_history[end]], m_l1.gamma, m_l1.c,
                                                         m_l1.sigma_s, m_l1.trans_type)[1]
        z_last = [1.0, m_l1.y_history[end], m_l1.y_history[end - 1]]
        yhat_0 = dot(z_last, m_l1.phi1) * (1.0 - G_last) + dot(z_last, m_l1.phi2) * G_last
        @test f_l1.forecast[1] ≈ yhat_0 atol=0.06 * f_l1.se[1]

        # Pillar 3: LSTR2 uses nc = 2 (npar = 2k + 3, not hardcoded 2k + 2)
        m_l2 = estimate_star(y_st, 2; d=1, type=:lstr2, n_gamma=8, n_c=8, max_iter=200)
        npar2 = 2 * m_l2.k + 1 + length(m_l2.c)
        @test npar2 == 9
        pool2 = MacroEconometricModels._bootstrap_residual_pool(m_l2.residuals, npar2;
                                                                center=true, dof_adjust=true)
        f_l2 = forecast(m_l2, 1; n_sim=6000, conf_level=0.90, rng=Xoshiro(116933))
        @test f_l2.se[1] ≈ sqrt(mean(abs2, pool2)) rtol=0.04

        # Pillar 3: explicit centering test on uncentered shifted vector via shared helper
        pool_shift = MacroEconometricModels._bootstrap_residual_pool(m_l1.residuals .+ 5.0, npar1;
                                                                     center=true, dof_adjust=true)
        @test abs(mean(pool_shift)) < 1e-12
        @test pool_shift ≈ pool1 rtol=1e-12

        # Pillar 4: compact MC (T=50, p=2, n=48, npar=8, unscaled sqrt(40/48)=0.9129)
        R_mc = 60
        se_ratios = Float64[]
        cov68 = 0
        for r in 1:R_mc
            rng = Xoshiro(1169600 + r)
            yy = zeros(51)
            for t in 3:51
                G = 1.0 / (1.0 + exp(-6.0 * yy[t - 1]))
                yy[t] = (0.4 + 0.5 * yy[t - 1] - 0.1 * yy[t - 2]) * (1 - G) +
                        (-0.4 - 0.2 * yy[t - 1] + 0.1 * yy[t - 2]) * G + 0.5 * randn(rng)
            end
            m_mc = estimate_star(yy[1:50], 2; d=1, type=:lstr1, n_gamma=8, n_c=8, max_iter=200)
            f68 = forecast(m_mc, 1; n_sim=500, conf_level=0.68, rng=Xoshiro(1169800 + r))
            push!(se_ratios, f68.se[1] / sqrt(m_mc.sigma2))
            (f68.ci_lower[1] <= yy[51] <= f68.ci_upper[1]) && (cov68 += 1)
        end
        # Pre-fix mean ratio was ~0.913; post-fix tracks ~1.00
        @test 0.95 <= mean(se_ratios) <= 1.05
        @test 0.50 <= cov68 / R_mc <= 0.86
    end
end
