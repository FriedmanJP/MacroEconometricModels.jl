# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# EV-08 (#416): ARDL estimation + Pesaran–Shin–Smith (2001) bounds test.
#
# Oracle strategy (no invented numerics):
#   (1) Published-value spot-assert of the hard-coded PSS (2001) critical-value
#       tables: Case III, k=1, 5% F-bounds = 4.94 / 5.73 (Table CI(iii)) and
#       t-bounds = -2.86 / -3.22 (Table CII(iii)); the I(0) lower t-bound is
#       k-invariant for a given case.
#   (2) Analytic self-consistency: the ARDL long-run coefficient is the fixed
#       point θ = (Σβ)/(1−Σφ) of the difference equation, so a fixed-seed DGP
#       built with a KNOWN long-run multiplier recovers it (cross-check against
#       the closed form + a finite-difference delta-method SE).
#   (3) Cross-implementation within the test: the PSS bounds F equals an
#       independently-computed restricted/unrestricted-SSR joint F on the
#       conditional ECM design.
#   (4) Degenerate property: a strongly cointegrated pair ⇒ :cointegrated;
#       independent random walks ⇒ :not_cointegrated.
#   All statistics are compared to the bounds only — never a p-value.
#
# NOTE on the external `ardl` oracle: rather than relying on an external
# econometric package not available in this environment (or fabricating output),
# we rely on the analytic long-run-recovery oracle (2) — the ARDL long-run
# estimator's fixed point IS the cointegrating coefficient — plus the published
# PSS table spot-checks (1) (Kripfganz–Schneider 2018).

using Test, MacroEconometricModels, StatsAPI, Random, LinearAlgebra, Statistics

@testset "ARDL & PSS Bounds Test (EV-08 #416)" begin

    # -------------------------------------------------------------------------
    # Fixed-seed DGPs
    # -------------------------------------------------------------------------
    # Cointegrated system with a KNOWN long-run multiplier θ_true on x, on the
    # shared simulator (DGP-04 #793). The old EC form
    #   y_t = y_{t-1} − φ·(y_{t-1} − θ·x_{t-1}) + ψ·Δx_t + ε_t
    # is the levels ARDL(1,1) y = (1−φ)·y_1 + ψ·x + (φθ−ψ)·x_1; x is a RW
    # (rho_x = 1). Renamed: `coint_dgp` meant different things in test_ardl.jl
    # and test_cointreg.jl. (Shared σ = 1 replaces the old σ = 0.3.)
    function _ardl_ec_dgp(; T=300, θ=2.0, φ=0.4, ψ=0.5, seed=20240716)
        d = dgp_ardl(Xoshiro(seed); phi=1 - φ, beta0=ψ, beta1=φ * θ - ψ,
                     rho_x=1.0, c=0.0, T=T)
        (d.y, d.x)
    end

    # -------------------------------------------------------------------------
    # (1) Published PSS (2001) critical-value spot-checks
    # -------------------------------------------------------------------------
    @testset "PSS 2001 critical-value tables" begin
        y, x = _ardl_ec_dgp()
        m = estimate_ardl(y, x; p=1, q=1, case=3)
        bt = test_bounds(m; alpha=0.05)          # Case III, k=1
        @test bt isa StatsAPI.HypothesisTest

        @test bt.levels == [0.10, 0.05, 0.025, 0.01]
        li5 = 2                                    # index of the 5% column
        # Case III, k=1, 5% F-bounds — PSS (2001) Table CI(iii): 4.94 / 5.73
        @test bt.f_lower[li5] == 4.94
        @test bt.f_upper[li5] == 5.73
        # Case III, k=1, 5% t-bounds — PSS (2001) Table CII(iii): -2.86 / -3.22
        @test bt.t_lower[li5] == -2.86
        @test bt.t_upper[li5] == -3.22
        # 10% and 1% F-bounds (Table CI(iii), k=1)
        @test bt.f_lower[1] == 4.04 && bt.f_upper[1] == 4.78
        @test bt.f_lower[4] == 6.84 && bt.f_upper[4] == 7.84

        # The I(0) t lower-bound is k-invariant for a given case (Case III, 5%).
        m2 = estimate_ardl(y, hcat(x, cumsum(randn(Xoshiro(1), length(y)))); p=1, q=[1,1], case=3)
        bt2 = test_bounds(m2)
        @test bt2.k == 2
        @test bt2.t_lower[li5] == -2.86            # same I(0) as k=1
        @test bt2.f_lower[li5] == 3.79             # Case III, k=2, 5% (Table CI(iii))
        @test bt2.f_upper[li5] == 4.85
    end

    # -------------------------------------------------------------------------
    # (2) Long-run coefficient recovery + closed-form / delta-method checks
    # -------------------------------------------------------------------------
    @testset "long-run coefficients (analytic)" begin
        θ_true = 2.0
        y, x = _ardl_ec_dgp(; θ=θ_true, T=400)
        m = estimate_ardl(y, x; p=2, q=2, case=3)
        lr = long_run(m)

        # Recovery of the true long-run multiplier.
        @test isapprox(lr.theta[1], θ_true; atol=0.15)
        @test lr.se[1] > 0

        # Closed-form reconstruction θ = (Σβ_x)/(1−Σφ) from raw coefficients.
        b = m.coef
        denom = 1 - sum(b[m.ar_idx])
        num = sum(b[m.x_idx[1]])
        @test isapprox(lr.theta[1], num / denom; rtol=1e-12)
        @test isapprox(lr.denom, denom; rtol=1e-12)

        # Delta-method SE cross-check via a finite-difference Jacobian of θ(coef).
        V = m.vcov
        θfun(bb) = sum(bb[m.x_idx[1]]) / (1 - sum(bb[m.ar_idx]))
        g = zeros(length(b))
        h = 1e-6
        for i in eachindex(b)
            bp = copy(b); bp[i] += h
            bm = copy(b); bm[i] -= h
            g[i] = (θfun(bp) - θfun(bm)) / (2h)
        end
        se_fd = sqrt(dot(g, V * g))
        @test isapprox(lr.se[1], se_fd; rtol=1e-4)
    end

    # -------------------------------------------------------------------------
    # (3) ECM re-parameterisation + bounds-F cross-check (independent SSR-F)
    # -------------------------------------------------------------------------
    @testset "ECM form & bounds-F cross-check" begin
        y, x = _ardl_ec_dgp(; T=300)
        m = estimate_ardl(y, x; p=1, q=1, case=3)   # ARDL(1,1), Case III
        ecm = MacroEconometricModels.ecm_form(m)

        # Speed of adjustment α = Σφ − 1 = −(1−Σφ) = −denom; and α < 0 (error-correcting).
        @test isapprox(ecm.alpha, sum(m.coef[m.ar_idx]) - 1; rtol=1e-12)
        @test isapprox(ecm.alpha, -long_run(m).denom; rtol=1e-12)
        @test ecm.alpha < 0

        # Independent computation of the PSS F via restricted/unrestricted SSR on the
        # conditional ECM design (same effective sample). Unrestricted ECM:
        #   Δy_t = c + ρ y_{t-1} + δ x_{t-1} + ω Δx_t + u_t   (exact reparam of the ARDL)
        # Restricted drops the level terms {ρ, δ}. F = ((SSR_r−SSR_u)/2)/(SSR_u/(n−4)).
        N = length(y)
        rows = 2:N                                  # L = max(p,q) = 1
        Δy = [y[t] - y[t-1] for t in rows]
        ylag = [y[t-1] for t in rows]
        xlag = [x[t-1] for t in rows]
        Δx = [x[t] - x[t-1] for t in rows]
        n = length(Δy)
        Xu = hcat(ones(n), ylag, xlag, Δx)
        bu = Xu \ Δy; ru = Δy - Xu * bu; ssr_u = sum(abs2, ru)
        Xr = hcat(ones(n), Δx)
        br = Xr \ Δy; rr = Δy - Xr * br; ssr_r = sum(abs2, rr)
        Fssr = ((ssr_r - ssr_u) / 2) / (ssr_u / (n - 4))

        bt = test_bounds(m)
        @test isapprox(bt.fstat, Fssr; rtol=1e-8)

        # ECM unrestricted SSR must equal the levels-ARDL SSR (exact reparam).
        @test isapprox(ssr_u, m.ssr; rtol=1e-8)

        # Independent t-ratio on the y_{t-1} level from the ECM regression.
        XtXinv = inv(Xu' * Xu)
        se_rho = sqrt((ssr_u / (n - 4)) * XtXinv[2, 2])
        t_ecm = bu[2] / se_rho
        @test isapprox(bt.tstat, t_ecm; rtol=1e-6)
    end

    # -------------------------------------------------------------------------
    # (4) Cointegration decisions (degenerate property oracle)
    # -------------------------------------------------------------------------
    @testset "bounds-test decisions" begin
        # Strongly cointegrated pair ⇒ reject H0 (F above I(1), t below I(1)).
        y, x = _ardl_ec_dgp(; T=300, φ=0.5)
        bt = test_bounds(estimate_ardl(y, x; p=1, q=0, case=3))
        @test bt.f_decision == :cointegrated
        @test bt.t_decision == :cointegrated
        @test bt.fstat > bt.f_upper[2]

        # Independent random walks ⇒ do not reject (F below I(0)).
        # H0 draws from the shared spurious simulator (DGP-04 #793). 100
        # draws at T = 500: with 20 draws the count is Binomial noise;
        # 100 draws pin the size and T = 500 shrinks finite-sample size
        # distortion toward the 5% nominal (mean 5, sd ≈ 2.2 — the 12 bar
        # is ≈3σ).
        nrej = let n = 0
            for s in 1:100
                d = dgp_cointreg(Xoshiro(500 + s); T=500, spurious=true)
                b = test_bounds(estimate_ardl(d.y, d.X[:, 1]; p=1, q=0, case=3))
                b.f_decision == :cointegrated && (n += 1)
            end
            n
        end
        # A correctly-sized 5% test rejects on pure noise only rarely.
        @test nrej <= 12
    end

    # -------------------------------------------------------------------------
    # Estimation / selection mechanics
    # -------------------------------------------------------------------------
    @testset "estimation & IC selection" begin
        y, x = _ardl_ec_dgp(; T=300)
        m = estimate_ardl(y, x; p=2, q=3, case=3)
        @test m.p == 2 && m.q == [3]
        @test m.n == length(y) - 3            # L = max(2,3) = 3
        @test m.K == length(m.coef) == 1 + 2 + 4   # intercept + 2 AR + (q+1) x lags
        @test length(m.residuals) == m.n
        @test isapprox(m.fitted + m.residuals, m.y; rtol=1e-10)

        # BIC selects the true ARDL(1,1) order (DGP-04 #793; the old
        # `1 ≤ p ≤ 3` passed for any selection. Probed exact on this DGP).
        mg = estimate_ardl(y, x; p=:auto, q=:auto, max_p=3, max_q=3, ic=:bic, case=3)
        @test mg.selected
        @test mg.p == 1 && mg.q == [1]
        @test mg.ic == :bic

        # Deterministics per case.
        @test estimate_ardl(y, x; p=1, q=1, case=1).trend == :none
        @test estimate_ardl(y, x; p=1, q=1, case=3).intercept_col > 0
        m5 = estimate_ardl(y, x; p=1, q=1, case=5)
        @test m5.trend == :trend && m5.trend_col > 0
        # Trend coefficient ≈ 0 on the trendless DGP (DGP-04 #793; probed
        # −0.00068, bound 0.01), and recovers a planted trend up to the AR
        # propagation τ = δ(1−φ): τ̂/(1−φ̂) ≈ δ (probed 0.019 vs 0.02).
        @test abs(m5.coef[m5.trend_col]) < 0.01
        t = collect(1.0:length(y))
        m5t = estimate_ardl(y .+ 0.02 .* t, x; p=1, q=1, case=5)
        phihat = sum(m5t.coef[m5t.ar_idx])
        @test m5t.coef[m5t.trend_col] / (1 - phihat) ≈ 0.02 atol=0.01

        # StatsAPI surface.
        @test nobs(m) == m.n
        @test length(coef(m)) == m.K
        @test length(stderror(m)) == m.K
    end

    # -------------------------------------------------------------------------
    # Multi-regressor & case handling
    # -------------------------------------------------------------------------
    @testset "multi-regressor & cases" begin
        rng = Xoshiro(5)
        T = 300
        x1 = cumsum(randn(rng, T)); x2 = cumsum(randn(rng, T))
        y = zeros(T)
        for t in 2:T
            y[t] = y[t-1] - 0.4*(y[t-1] - 1.5*x1[t-1] - 0.8*x2[t-1]) + 0.3*randn(rng)
        end
        X = hcat(x1, x2)
        m = estimate_ardl(y, X; p=1, q=[1, 1], case=3, xnames=["x1", "x2"])
        lr = long_run(m)
        @test length(lr.theta) == 2
        @test isapprox(lr.theta[1], 1.5; atol=0.3)
        @test isapprox(lr.theta[2], 0.8; atol=0.3)

        bt = test_bounds(m)
        @test bt.k == 2

        # Case IV (restricted trend) ⇒ t-bounds undefined.
        m4 = estimate_ardl(y, X; p=1, q=[1, 1], case=4)
        bt4 = test_bounds(m4)
        @test bt4.t_decision == :undefined
        @test all(isnan, bt4.t_lower)
        @test !isnan(bt4.f_lower[2])   # F-bounds still defined (Case IV, k=2)
    end

    # -------------------------------------------------------------------------
    # Input validation & error paths
    # -------------------------------------------------------------------------
    @testset "validation" begin
        y, x = _ardl_ec_dgp(; T=120)
        @test_throws ArgumentError estimate_ardl(y, x; p=1, q=1, case=6)
        @test_throws ArgumentError estimate_ardl(y, x; p=1, q=1, ic=:hqic)
        @test_throws ArgumentError estimate_ardl(y[1:50], x; p=1, q=1)      # length mismatch
        m = estimate_ardl(y, x; p=1, q=1, case=3)
        @test_throws ArgumentError test_bounds(m; cv_source=:foo)
        @test_throws ArgumentError test_bounds(m; alpha=0.075)              # not tabulated
        @test_throws ArgumentError test_bounds(m; cv_source=:narayan, alpha=0.025)
        @test_throws ArgumentError test_bounds(m; case=9)
        # Incompatible case override must throw ArgumentError (H-06)
        @test_throws ArgumentError test_bounds(m; case=1)
        @test_throws ArgumentError test_bounds(m; case=4)
        m1_val = estimate_ardl(y, x; p=1, q=1, case=1)
        @test_throws ArgumentError test_bounds(m1_val; cv_source=:narayan)  # Case I not in Narayan (2005)
        # k beyond the tabulated range (k>10 for :pss, k>7 for :narayan) is rejected.
        rng = Xoshiro(8)   # DGP-04: explicit rng (was global RNG)
        bigX = randn(rng, 200, 11)
        mbig = estimate_ardl(cumsum(randn(rng, 200)), cumsum(bigX, dims=1); p=1,
                             q=fill(0, 11), case=3)
        @test_throws ArgumentError test_bounds(mbig)
        medX = randn(Xoshiro(9), 200, 8)
        m8 = estimate_ardl(cumsum(randn(Xoshiro(10), 200)), cumsum(medX, dims=1); p=1,
                           q=fill(0, 8), case=3)
        @test_throws ArgumentError test_bounds(m8; cv_source=:narayan)
    end

    # -------------------------------------------------------------------------
    # Wave 3 regressions: H-05 (Narayan 2005 finite-sample bounds),
    # H-06 (case override in restriction matrix R), M-10 (partial auto-select)
    # -------------------------------------------------------------------------
    @testset "Wave 3 regressions (H-05, H-06, M-10)" begin
        @testset "H-05: Narayan (2005) finite-sample bounds tables & 1/n interpolation" begin
            # Exact table spot-checks via _narayan_bounds at tabulated n = 30, 50, 80
            fl2, fu2, tl2, tu2 = MacroEconometricModels._narayan_bounds(2, 1, 30)
            @test fl2 ≈ [3.303, 4.090, 6.027] atol=1e-12
            @test fu2 ≈ [3.797, 4.663, 6.760] atol=1e-12
            @test all(isnan, tl2) && all(isnan, tu2)

            fl3_30, fu3_30, _, _ = MacroEconometricModels._narayan_bounds(3, 1, 30)
            fl3_50, fu3_50, _, _ = MacroEconometricModels._narayan_bounds(3, 1, 50)
            fl3_80, fu3_80, _, _ = MacroEconometricModels._narayan_bounds(3, 1, 80)
            fl3_42, fu3_42, _, _ = MacroEconometricModels._narayan_bounds(3, 1, 42)
            fl3_40, fu3_40, _, _ = MacroEconometricModels._narayan_bounds(3, 1, 40)
            fl3_45, fu3_45, _, _ = MacroEconometricModels._narayan_bounds(3, 1, 45)
            fl3_big, fu3_big, _, _ = MacroEconometricModels._narayan_bounds(3, 1, 5000)
            @test fl3_30[2] ≈ 5.395 && fu3_30[2] ≈ 6.350
            @test fl3_50[2] ≈ 5.220 && fu3_50[2] ≈ 6.070
            @test fl3_80[2] ≈ 5.060 && fu3_80[2] ≈ 5.930
            # Strict finite-sample tightening over asymptotic PSS (4.94, 5.73) and monotone decay
            @test fu3_30[2] > fu3_50[2] > fu3_80[2] > 5.73
            # Interior 1/n interpolation brackets cleanly
            @test fu3_45[2] < fu3_42[2] < fu3_40[2]
            # Large-n 1/n tail smoothly approaches PSS asymptotic (4.94, 5.73)
            @test isapprox(fl3_big[2], 4.94; atol=0.02)
            @test isapprox(fu3_big[2], 5.73; atol=0.02)

            # End-to-end test_bounds(m; cv_source=:narayan) on small sample (n=40)
            y41, x41 = _ardl_ec_dgp(; T=41, seed=202605)
            m40 = estimate_ardl(y41, x41; p=1, q=1, case=3)
            @test m40.n == 40
            bt_nar = test_bounds(m40; cv_source=:narayan, alpha=0.05)
            bt_pss = test_bounds(m40; cv_source=:pss, alpha=0.05)
            @test bt_nar.cv_source === :narayan
            @test bt_nar.levels == [0.10, 0.05, 0.01]
            @test bt_nar.fstat ≈ bt_pss.fstat atol=1e-12
            @test bt_nar.f_upper[2] ≈ 6.160 atol=1e-12
            @test bt_nar.f_upper[2] > bt_pss.f_upper[2]
            @test bt_nar.t_decision === :undefined
            @test occursin("Narayan (2005)", sprint(show, bt_nar))
        end

        @testset "H-06: test_bounds(m; case=...) updates restriction matrix R" begin
            y, x = _ardl_ec_dgp(; T=200, seed=202606)
            m2 = estimate_ardl(y, x; p=1, q=1, case=2)
            m3 = estimate_ardl(y, x; p=1, q=1, case=3)
            bt2 = test_bounds(m2)
            bt3 = test_bounds(m3)
            bt3_as_2 = test_bounds(m3; case=2)
            bt2_as_3 = test_bounds(m2; case=3)
            @test bt3_as_2.fstat ≈ bt2.fstat rtol=1e-12
            @test bt2_as_3.fstat ≈ bt3.fstat rtol=1e-12
            @test !isapprox(bt3_as_2.fstat, bt3.fstat; rtol=1e-4)

            m4 = estimate_ardl(y, x; p=1, q=1, case=4)
            m5 = estimate_ardl(y, x; p=1, q=1, case=5)
            @test test_bounds(m5; case=4).fstat ≈ test_bounds(m4).fstat rtol=1e-12
            @test test_bounds(m4; case=5).fstat ≈ test_bounds(m5).fstat rtol=1e-12
        end

        @testset "M-10: partial auto-selection optimizes conditional grid" begin
            y, x = _ardl_ec_dgp(; T=200, seed=202610)
            # Fixed p=5 > max_p=2 with q=:auto must search conditional on p=5 without error
            mp = estimate_ardl(y, x; p=5, q=:auto, max_p=2, max_q=2, ic=:bic, case=3)
            @test mp.p == 5 && mp.selected
            # Compare directly against manual BIC across q ∈ 0:2 at fixed p=5 on common sample
            bics_q = [let
                Xd, yeff, = MacroEconometricModels._ardl_design(y, reshape(x, :, 1), 5, [qq], 3;
                                                                row_start=6, xnames=["x1"], yname="y")
                _, _, _, _, ssr, = MacroEconometricModels._ardl_ols(Xd, yeff)
                MacroEconometricModels._ardl_ic(ssr, length(yeff), size(Xd, 2))[3]
            end for qq in 0:2]
            @test mp.q == [argmin(bics_q) - 1]

            # Fixed q=2 with p=:auto optimizes conditional on q=2
            mq = estimate_ardl(y, x; p=:auto, q=2, max_p=3, max_q=1, ic=:bic, case=3)
            @test mq.q == [2] && mq.selected
        end
    end

    # -------------------------------------------------------------------------
    # Integer input + vector convenience
    # -------------------------------------------------------------------------
    @testset "input conversion" begin
        yi = round.(Int, cumsum(randn(Xoshiro(3), 150)) .* 10)
        xi = round.(Int, cumsum(randn(Xoshiro(4), 150)) .* 10)
        m = estimate_ardl(yi, xi; p=1, q=1, case=3)     # Int vectors → Float64
        @test m isa ARDLModel{Float64}
        @test m.q == [1]
    end

    # -------------------------------------------------------------------------
    # Display & references render without error, and NEVER emit a p-value
    # -------------------------------------------------------------------------
    @testset "display & refs" begin
        y, x = _ardl_ec_dgp(; T=200)
        m = estimate_ardl(y, x; p=1, q=1, case=3)
        bt = test_bounds(m)

        io = IOBuffer(); show(io, m); s = String(take!(io))
        @test occursin("ARDL", s)
        @test occursin("Long-run", s)
        @test occursin("Error-correction", s)

        io = IOBuffer(); show(io, bt); sb = String(take!(io))
        @test occursin("Bounds", sb)
        @test occursin("I(0)", sb) && occursin("I(1)", sb)
        # A bounds test must never print a COMPUTED p-value: no p-value column
        # header, and the output explicitly documents that none is defined.
        @test !occursin("P>|", sb)
        @test occursin("no p-value is defined", sb)

        io = IOBuffer(); report(io, m); @test !isempty(String(take!(io)))
        io = IOBuffer(); report(io, bt); @test !isempty(String(take!(io)))

        rs = sprint(io -> refs(io, m)); @test occursin("Pesaran", rs)
        rb = sprint(io -> refs(io, bt)); @test occursin("Pesaran", rb)
    end

    @testset "DIAG-03 (#980) ARDL collinearity" begin
        rng = Xoshiro(9804)
        T_len = 120
        x1 = cumsum(randn(rng, T_len))
        x2 = cumsum(randn(rng, T_len))
        X_ref = hcat(x1, x2)
        X_col = hcat(x1, x2, x1 .+ x2)
        y = zeros(T_len)
        for t in 2:T_len
            y[t] = 0.4 * y[t-1] + 0.8 * x1[t] - 0.5 * x2[t] + 0.3 * randn(rng)
        end
        m_ref = estimate_ardl(y, X_ref; p=1, q=0, case=3)
        m_col = estimate_ardl(y, X_col; p=1, q=0, case=3)
        @test count(m_col.omitted) == 1
        @test m_col.omitted[end] == true
        @test MacroEconometricModels.dof_residual(m_col) == MacroEconometricModels.dof_residual(m_ref)
        @test coef(m_col)[1:length(coef(m_ref))] ≈ coef(m_ref) atol = 1e-12
        @test_throws SingularSystemError estimate_ardl(y, X_col; p=1, q=0, case=3, collinearity=:error)
    end

    @testset "RPT-03 ARDL dates propagation and header" begin
        y, x = _ardl_ec_dgp(; T=120)
        dates_vec = ["$(1990 + div(t - 1, 4))Q$(mod1(t, 4))" for t in 1:120]
        tsy = TimeSeriesData(y; varname="cons", dates=dates_vec)
        tsx = TimeSeriesData(reshape(x, :, 1); varnames=["inc"], dates=dates_vec)
        m = estimate_ardl(tsy, tsx; p=1, q=1, case=3)
        @test m.dates == dates_vec
        s = sprint(show, m)
        @test occursin("Sample (adjusted)", s)
        @test occursin("1990Q2 – 2019Q4", s)
        @test occursin("L1.cons", s)
        @test occursin("L1.inc", s)
        @test occursin("EC1", s)
    end

    @testset "Wave 4B F5, G6, D6 & L1-L2: ARDL validation, grid df guard, dof/aic & confint" begin
        rng = Xoshiro(20416)
        y_ok, x_ok = _ardl_ec_dgp(; T=100)
        # D6: dof includes +1 for σ² matching aic/bic while dof_residual = n - k_eff
        m_ok = estimate_ardl(y_ok, x_ok; p=1, q=1, case=3)
        @test dof(m_ok) == m_ok.K + 1
        @test MacroEconometricModels.dof_residual(m_ok) == m_ok.n - m_ok.K
        @test aic(m_ok) ≈ -2 * loglikelihood(m_ok) + 2 * dof(m_ok) atol=1e-10
        @test bic(m_ok) ≈ -2 * loglikelihood(m_ok) + log(nobs(m_ok)) * dof(m_ok) atol=1e-10

        # L1-L2: confint uses dof_residual(m), agreeing with reference when collinear columns omitted
        x1 = cumsum(randn(rng, 80))
        x2 = cumsum(randn(rng, 80))
        y_c = zeros(80)
        for t in 2:80
            y_c[t] = 0.4 * y_c[t - 1] + 0.7 * x1[t] - 0.3 * x2[t] + 0.3 * randn(rng)
        end
        m_ref = estimate_ardl(y_c, hcat(x1, x2); p=1, q=0, case=3)
        m_col = estimate_ardl(y_c, hcat(x1, x2, x1 .+ x2); p=1, q=0, case=3)
        @test confint(m_col; level=0.95)[1:length(coef(m_ref)), :] ≈ confint(m_ref; level=0.95) atol=1e-10

        # G6: _ardl_grid skips underdetermined (p, q) cells and throws if none feasible
        X_short = randn(rng, 14, 2)
        y_short = randn(rng, 14)
        m_grid = estimate_ardl(y_short, X_short; p=:auto, q=:auto, max_p=3, max_q=3, case=3)
        @test m_grid.n > m_grid.K && isfinite(m_grid.aic)
        @test_throws ArgumentError estimate_ardl(randn(rng, 6), randn(rng, 6, 3);
                                                 p=:auto, q=:auto, max_p=2, max_q=2, case=3)

        # F5: NaN / Inf rejected cleanly
        y_nan = copy(y_ok); y_nan[3] = NaN
        x_inf = copy(x_ok); x_inf[4] = Inf
        @test_throws DataValidationError estimate_ardl(y_nan, x_ok; p=1, q=1)
        @test_throws DataValidationError estimate_ardl(y_ok, x_inf; p=1, q=1)
    end
end
