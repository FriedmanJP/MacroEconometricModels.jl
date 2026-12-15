# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# EV-16 (#424): Multivariate GARCH — CCC (Bollerslev 1990), DCC/cDCC (Engle 2002 /
# Aielli 2013), scalar/diagonal BEKK(1,1) (Engle-Kroner 1995).
#
# Oracle strategy (per docs/plans/2026-07-16-ev-series-specs.json), no invented numerics:
#   (1) NESTING, MACHINE-TOL [primary]: CCC ≡ DCC with a=b=0. The DCC correlation
#       recursion at a=b=0 gives R_t = corr(Q̄) constant = the CCC correlation,
#       reproduced to ~1e-12.
#   (2) CORRELATION TARGETING IDENTITY, MACHINE-TOL: Q̄ = (1/T) Σ z_t z_t' recovered
#       exactly from the standardized residuals.
#   (3) MARGIN REPRODUCTION, MACHINE-TOL: each CCC/DCC margin equals the standalone
#       `estimate_garch` fit on that column (same ω,α,β), since the margins ARE the
#       reused univariate estimator.
#   (4) POSITIVE SEMIDEFINITENESS: every conditional Σ_t on the fitted path has
#       min-eigenvalue ≥ −tol (CCC, DCC, scalar & diagonal BEKK).
#   (5) CORRELATION BOUNDS: every conditional correlation ∈ [−1,1] with unit diagonal.
#   (6) PARAMETER RECOVERY: a fixed-seed T=3000 DCC(a=0.05,b=0.90,ρ̄=0.3) path recovers
#       (a,b) within a loose stated tolerance, and DCC log-lik ≥ CCC log-lik (nesting).
#   (7) CROSS-IMPL KNOWN-VALUE (documented, NOT asserted): R `rmgarch::dccfit`.
#       `rmgarch` is NOT installed in this environment — its dependency tree
#       (`rugarch`, `Rmpfr`, `SkewHyperbolic`, `GeneralizedHyperbolic`, …) fails to
#       build within the harness time budget — so no decimals are hard-coded
#       (fabrication is disallowed). The reference cross-check would be
#       (Ghalanos, rmgarch ≥ 1.3, standard DCC(1,1) with GARCH(1,1) norm margins):
#           library(rmgarch)
#           uspec <- multispec(replicate(2, ugarchspec(
#               variance.model=list(model="sGARCH", garchOrder=c(1,1)),
#               mean.model=list(armaOrder=c(0,0), include.mean=TRUE),
#               distribution.model="norm")))
#           dccspec2 <- dccspec(uspec, dccOrder=c(1,1), distribution="mvnorm")
#           fit <- dccfit(dccspec2, data = Y)
#           # coef(fit): ..., [Joint]dcca1 (=a), [Joint]dccb1 (=b); likelihood(fit);
#           # rcor(fit)[,,t] gives R_t.
#       reproducing Q_t = (1−a−b)Q̄ + a z_{t−1}z_{t−1}' + b Q_{t−1},
#       R_t = diag(Q_t)^{−1/2} Q_t diag(Q_t)^{−1/2}. Oracles (1)–(6) pin the estimator
#       to ground truth instead.

using Test
using MacroEconometricModels
using Random
using Statistics
using LinearAlgebra
using StatsAPI

const _MG = MacroEconometricModels

# --- fixed-seed simulators ---------------------------------------------------

"""Bivariate series with CONSTANT correlation (drives CCC and the DCC→CCC collapse)."""
function _sim_ccc(T::Int; rho=0.4, seed=42)
    rng = Xoshiro(seed)
    Y = zeros(T, 2); h1 = 1.0; h2 = 1.0
    for t in 2:T
        h1 = 0.05 + 0.10 * Y[t-1, 1]^2 + 0.85 * h1
        h2 = 0.05 + 0.10 * Y[t-1, 2]^2 + 0.85 * h2
        z1 = randn(rng); z2 = randn(rng)
        Y[t, 1] = sqrt(h1) * z1
        Y[t, 2] = sqrt(h2) * (rho * z1 + sqrt(1 - rho^2) * z2)
    end
    Y
end

"""Bivariate DCC(1,1) process with time-varying correlation and GARCH(1,1) margins."""
function _sim_dcc(T::Int; a=0.05, b=0.90, rho=0.3, seed=7)
    rng = Xoshiro(seed)
    Qbar = [1.0 rho; rho 1.0]; Q = copy(Qbar)
    Y = zeros(T, 2); h = [1.0, 1.0]
    for t in 1:T
        d = sqrt.(diag(Q)); R = Q ./ (d * d'); R = (R + R') / 2
        L = cholesky(Symmetric(R)).L
        zt = L * randn(rng, 2)
        e = sqrt.(h) .* zt
        Y[t, :] = e
        Q = (1 - a - b) * Qbar + a * (zt * zt') + b * Q; Q = (Q + Q') / 2
        for i in 1:2
            h[i] = 0.02 + 0.08 * e[i]^2 + 0.90 * h[i]
        end
    end
    Y
end

_min_eig(H) = minimum(eigen(Symmetric(Matrix(H))).values)

@testset "Multivariate GARCH (EV-16)" begin
    tol = 1e-10

    @testset "CCC estimation & structure" begin
        Y = _sim_ccc(700)
        m = estimate_ccc(Y)
        @test m.kind === :ccc
        @test m.n == 2
        @test length(m.margins) == 2
        @test size(m.H) == (2, 2, 700)
        @test m.loglik < 0  # T159: MGARCH ll on 700 obs (seed-fixed; verified by green run)
        @test m.converged

        # (5) correlation bounds + unit diagonal (constant R)
        @test m.R[1, 1] ≈ 1 atol = tol
        @test m.R[2, 2] ≈ 1 atol = tol
        @test -1 ≤ m.R[1, 2] ≤ 1
        @test issymmetric(m.R)

        # (4) every Σ_t PSD
        @test all(_min_eig(m.H[:, :, t]) ≥ -1e-8 for t in 1:size(m.H, 3))

        # accessors
        @test covariances(m) === m.H
        R3 = correlations(m)
        @test size(R3) == (2, 2, 700)
        @test all(R3[:, :, t] ≈ m.R for t in (1, 350, 700))  # constant broadcast
        V = variances(m)
        @test size(V) == (700, 2)
        @test all(V[t, i] ≈ m.H[i, i, t] for t in (1, 200), i in 1:2)
        @test all(V .> 0)
    end

    @testset "(3) CCC margins reproduce standalone estimate_garch" begin
        Y = _sim_ccc(700)
        m = estimate_ccc(Y)
        for i in 1:2
            g = estimate_garch(Y[:, i], 1, 1)
            @test m.margins[i].omega ≈ g.omega atol = 1e-8
            @test m.margins[i].alpha[1] ≈ g.alpha[1] atol = 1e-8
            @test m.margins[i].beta[1] ≈ g.beta[1] atol = 1e-8
        end
    end

    @testset "(2) correlation-targeting identity Q̄ = (1/T)Σ zₜz'ₜ" begin
        Y = _sim_ccc(500)
        m = estimate_ccc(Y)
        z = hcat(m.margins[1].standardized_residuals, m.margins[2].standardized_residuals)
        Qbar = _MG._uncentered_Q(z)
        @test Qbar ≈ (transpose(z) * z) / size(z, 1) atol = tol
        @test issymmetric(Qbar)
        # CCC R is the normalization of Q̄
        @test m.R ≈ _MG._corr_from_cov(Qbar) atol = tol
    end

    @testset "(1) NESTING: CCC ≡ DCC with a=b=0" begin
        Y = _sim_ccc(600)
        m = estimate_ccc(Y)
        z = hcat(m.margins[1].standardized_residuals, m.margins[2].standardized_residuals)
        Qbar = _MG._uncentered_Q(z)
        Rpath = _MG._dcc_R_path(z, 0.0, 0.0, Qbar; correction = :none)
        # a=b=0 ⇒ Q_t constant = Q̄ ⇒ R_t = CCC correlation, for every t
        @test all(isapprox(Rpath[:, :, t], m.R; atol = tol) for t in 1:size(Rpath, 3))
    end

    @testset "DCC estimation, bounds & PSD" begin
        Y = _sim_dcc(1500)
        m = estimate_dcc(Y)
        @test m.kind === :dcc
        @test m.correction === :none
        @test length(m.params) == 2
        a, b = m.params
        @test a ≥ 0
        @test b ≥ 0
        @test a + b < 1
        @test size(m.R) == (2, 2, 1500)   # time-varying

        # (5) correlations in [-1,1], unit diagonal across the whole path
        R = correlations(m)
        @test all(isapprox(R[1, 1, t], 1; atol = 1e-9) for t in 1:size(R, 3))
        @test all(isapprox(R[2, 2, t], 1; atol = 1e-9) for t in 1:size(R, 3))
        @test all(-1 ≤ R[1, 2, t] ≤ 1 for t in 1:size(R, 3))

        # (4) PSD across path
        @test all(_min_eig(m.H[:, :, t]) ≥ -1e-8 for t in 1:size(m.H, 3))

        # second-stage SEs finite & positive (interior estimate)
        se = stderror(m)
        @test length(se) == 2
        # T159: kept — positivity below is the pin for SEs.
        @test all(isfinite, se)
        @test all(se .> 0)
    end

    @testset "(6) DCC parameter recovery + nesting log-lik" begin
        Y = _sim_dcc(3000; a = 0.05, b = 0.90, rho = 0.3)
        mc = estimate_ccc(Y)
        md = estimate_dcc(Y)
        a, b = md.params
        # loose recovery tolerance (two-step QMLE, finite sample)
        @test isapprox(a, 0.05; atol = 0.03)
        @test isapprox(b, 0.90; atol = 0.06)
        @test a + b < 1
        # DCC nests CCC ⇒ log-lik must be ≥ CCC (strictly higher for dynamic corr DGP)
        @test md.loglik ≥ mc.loglik - 1e-6
        @test md.loglik > mc.loglik + 10   # dynamic correlation is real here
    end

    @testset "cDCC (Aielli 2013) correction runs & stays valid" begin
        Y = _sim_dcc(1500)
        m = estimate_dcc(Y; correction = :aielli)
        @test m.correction === :aielli
        a, b = m.params
        @test a ≥ 0 && b ≥ 0 && a + b < 1
        R = correlations(m)
        @test all(-1 ≤ R[1, 2, t] ≤ 1 for t in 1:size(R, 3))
        @test all(_min_eig(m.H[:, :, t]) ≥ -1e-8 for t in 1:size(m.H, 3))
    end

    @testset "scalar BEKK estimation & PSD" begin
        Y = _sim_dcc(1200)
        m = estimate_bekk(Y)
        @test m.kind === :bekk
        @test m.bekk_kind === :scalar
        @test isempty(m.margins)          # BEKK models covariance directly
        @test length(m.params) == 2
        a, b = m.params
        @test a ≥ 0 && b ≥ 0 && a + b < 1
        @test size(m.H) == (2, 2, 1200)
        # (4) PSD across the whole path
        @test all(_min_eig(m.H[:, :, t]) ≥ -1e-8 for t in 1:size(m.H, 3))
        # unconditional covariance targeting: sample cov ≈ H̄
        resid = Y .- vec(mean(Y; dims = 1))'
        Sigbar = cov(resid; corrected = false)
        Hbar = dropdims(mean(m.H; dims = 3); dims = 3)
        @test isapprox(Hbar, Sigbar; rtol = 0.15)
        se = stderror(m)
        # T159: kept — positivity is the pin (already strong).
        @test all(isfinite, se) && all(se .> 0)
    end

    @testset "diagonal BEKK estimation & PSD" begin
        Y = _sim_dcc(1200)
        m = estimate_bekk(Y; kind = :diagonal)
        @test m.bekk_kind === :diagonal
        @test length(m.params) == 4       # [a1,a2,b1,b2]
        @test all(m.params .≥ 0)
        @test size(m.H) == (2, 2, 1200)
        @test all(_min_eig(m.H[:, :, t]) ≥ -1e-8 for t in 1:size(m.H, 3))
    end

    @testset "forecast shapes & PSD" begin
        Y = _sim_dcc(1000)
        for m in (estimate_ccc(Y), estimate_dcc(Y), estimate_bekk(Y),
                  estimate_bekk(Y; kind = :diagonal))
            fc = forecast(m, 8)
            @test fc isa MGARCHForecast{Float64}
            @test fc isa AbstractForecastResult{Float64}
            @test point_forecast(fc) === fc.covariance
            @test !isempty(sprint(show, fc))
            f = fc.covariance
            @test size(f) == (2, 2, 8)
            @test all(_min_eig(f[:, :, k]) ≥ -1e-8 for k in 1:8)
            @test all(issymmetric(round.(f[:, :, k]; digits = 10)) for k in 1:8)
        end
        @test_throws ArgumentError forecast(estimate_ccc(Y), 0)
    end

    @testset "display, report & refs" begin
        Y = _sim_dcc(800)
        for m in (estimate_ccc(Y), estimate_dcc(Y), estimate_bekk(Y))
            io = IOBuffer()
            show(io, m)
            s = String(take!(io))
            @test occursin("Multivariate GARCH", s)
            @test occursin("Log-likelihood", s)
            rio = IOBuffer()
            refs(rio, m)
            @test length(String(take!(rio))) > 0
        end
    end

    @testset "plot_result views" begin
        Y = _sim_dcc(600)
        m = estimate_dcc(Y)
        p1 = plot_result(m; view = :correlations)
        @test p1 isa MacroEconometricModels.PlotOutput
        @test occursin("svg", p1.html)
        p2 = plot_result(m; view = :covariance_heatmap)
        @test p2 isa MacroEconometricModels.PlotOutput
        p3 = plot_result(m; view = :covariance_heatmap, at = 10)
        @test p3 isa MacroEconometricModels.PlotOutput
        @test_throws ArgumentError plot_result(m; view = :bogus)
        @test_throws ArgumentError plot_result(m; view = :covariance_heatmap, at = 10_000)
    end

    @testset "input validation & StatsAPI" begin
        @test_throws ArgumentError estimate_ccc(randn(Xoshiro(21), 100, 1))   # need ≥2 series
        @test_throws ArgumentError estimate_dcc(randn(Xoshiro(22), 100, 2); correction = :bad)
        @test_throws ArgumentError estimate_bekk(randn(Xoshiro(23), 100, 2); kind = :bad)
        Y = _sim_dcc(500)
        m = estimate_dcc(Y)
        @test StatsAPI.nobs(m) == 500
        @test StatsAPI.coef(m) == m.params
        @test StatsAPI.loglikelihood(m) == m.loglik
        @test StatsAPI.dof(m) > 2
        @test !StatsAPI.islinear(m)
        @test isempty(stderror(estimate_ccc(Y)))   # CCC has no second-stage params
    end

    # =========================================================================
    # Wave 3 regressions: C-04, H-02, H-03, H-04, M-01, M-07, L-10
    # =========================================================================
    @testset "Wave 3 regressions (C-04, H-02, H-03, H-04, M-01, M-07, L-10)" begin
        @testset "C-04: Aielli (2013) cDCC computes consistent target S_hat(a,b) != Qbar" begin
            rng = Xoshiro(202604)
            Tn = 2500; a_t = 0.14; b_t = 0.80; S_true = [1.0 0.7; 0.7 1.0]
            Q = copy(S_true); z = zeros(Tn, 2)
            for t in 1:Tn
                d = sqrt.(diag(Q)); R = Q ./ (d * d'); R = (R + R') / 2
                zt = cholesky(Symmetric(R)).L * randn(rng, 2)
                z[t, :] = zt
                qs = d .* zt
                Q = (1 - a_t - b_t) * S_true + a_t * (qs * qs') + b_t * Q
            end
            Qbar = _MG._uncentered_Q(z)
            Shat = _MG._aielli_target_S(a_t, b_t, z)
            @test !isapprox(Shat[1, 2], Qbar[1, 2]; atol=1e-3)
            # Aielli S_hat removes downward targeting bias on S_true[1,2]=0.7
            @test abs(Shat[1, 2] - S_true[1, 2]) < abs(Qbar[1, 2] - S_true[1, 2]) + 0.03

            m_cdcc = estimate_dcc(z; correction=:aielli)
            a_hat, b_hat = m_cdcc.params
            z_std = hcat([g.standardized_residuals for g in m_cdcc.margins]...)
            Shat_hat = _MG._aielli_target_S(a_hat, b_hat, z_std)
            @test m_cdcc.Rbar ≈ _MG._corr_from_cov(Shat_hat) atol=1e-8
            @test a_hat > 0.04 && b_hat > 0.5
        end

        @testset "H-02: diagonal BEKK rejects non-PSD intercept C*C'" begin
            # Verified counterexample where Sigbar .* (11' - aa' - bb') has eigmin < 0
            a_bad = [0.3, 0.1]; b_bad = [0.8, 0.95]
            Sigbar = [1.0 0.85; 0.85 1.0]
            Craw = _MG._bekk_diag_C_raw(a_bad, b_bad, Sigbar)
            @test _min_eig(Craw) < -0.01
            resid = randn(Xoshiro(202605), 100, 2)
            @test isinf(_MG._bekk_negloglik(vcat(a_bad, b_bad), resid, Sigbar, :diagonal, 2))
        end

        @testset "H-03: correlations(::MGARCHModel) time-varying & exact for BEKK" begin
            Y = _sim_dcc(800; a=0.08, b=0.88, rho=0.35, seed=202606)
            for kind in (:scalar, :diagonal)
                mb = estimate_bekk(Y; kind=kind)
                Rb = correlations(mb)
                @test size(Rb) == (2, 2, 800)
                @test maximum(abs, Rb[:, :, 1] .- Rb[:, :, end]) > 1e-4
                for t in (1, 100, 400, 800)
                    H = mb.H[:, :, t]
                    @test Rb[1, 2, t] ≈ H[1, 2] / sqrt(H[1, 1] * H[2, 2]) atol=1e-12
                    @test Rb[1, 1, t] ≈ 1.0 atol=1e-12
                    @test Rb[2, 2, t] ≈ 1.0 atol=1e-12
                end
            end
        end

        @testset "H-04: MGARCH dof/AIC/BIC exact & DCC strictly +2 params over CCC" begin
            rng = Xoshiro(202607)
            Y5 = randn(rng, 300, 5)
            mc = estimate_ccc(Y5)
            md = estimate_dcc(Y5)
            @test StatsAPI.dof(md) == StatsAPI.dof(mc) + 2
            @test aic(mc) ≈ -2 * loglikelihood(mc) + 2 * StatsAPI.dof(mc) atol=1e-8
            @test bic(mc) ≈ -2 * loglikelihood(mc) + StatsAPI.dof(mc) * log(nobs(mc)) atol=1e-8
            @test aic(md) ≈ -2 * loglikelihood(md) + 2 * StatsAPI.dof(md) atol=1e-8
            @test bic(md) ≈ -2 * loglikelihood(md) + StatsAPI.dof(md) * log(nobs(md)) atol=1e-8
            # No spurious -16.0 free AIC bonus for DCC over nested CCC on i.i.d. data
            @test aic(md) > aic(mc) - 1.0

            mb = estimate_bekk(Y5[:, 1:2])
            @test aic(mb) ≈ -2 * loglikelihood(mb) + 2 * StatsAPI.dof(mb) atol=1e-8
            @test bic(mb) ≈ -2 * loglikelihood(mb) + StatsAPI.dof(mb) * log(nobs(mb)) atol=1e-8
        end

        @testset "M-01, M-07, L-10: full vcov, boundary-safe SEs & show(p,q)" begin
            Y_const = _sim_ccc(500; rho=0.4, seed=202608)
            md_b = estimate_dcc(Y_const)
            se_b = stderror(md_b)
            @test all(isfinite, se_b) && all(se_b .>= 0)
            Vb = vcov(md_b)
            @test size(Vb) == (2, 2)
            @test Vb ≈ Vb' atol=1e-10
            @test sqrt.(diag(Vb)) ≈ se_b rtol=1e-10

            # L-10: display shows actual (p,q) order and finite margin SEs (not hardcoded GARCH(1,1)/NaN)
            mc21 = estimate_ccc(Y_const, 2, 1)
            s21 = sprint(show, mc21)
            @test occursin("GARCH(2,1)", s21)
            @test !occursin("NaN", s21)
        end
    end
end
