# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# EV-18 (#426): Heckman (1979) sample-selection model (two-step Heckit + FIML).

using Test
using MacroEconometricModels
using MacroEconometricModels: _mills, _heckman_negll
using LinearAlgebra, Statistics, Distributions, Random, Logging
import StatsAPI

# =============================================================================
# ORACLE — Wooldridge (2010) Example 17.5 / Greene sample-selection example on the
# Mroz (1987) 753-obs extract (== sampleSelection::Mroz87 == wooldridge::mroz).
# Specification:
#   selection: inlf ~ nwifeinc + educ + exper + expersq + age + kidslt6 + kidsge6
#   outcome:   lwage ~ educ + exper + expersq
#
# The two-step (heckit) reference is a *deterministic* base-R replication of
# sampleSelection::heckit (identical procedure); the exact R calls are:
#
#   library(wooldridge); data(mroz)
#   sel  <- glm(inlf ~ nwifeinc+educ+exper+expersq+age+kidslt6+kidsge6,
#               family=binomial(link="probit"), data=mroz)
#   imr  <- dnorm(predict(sel))/pnorm(predict(sel))
#   out  <- lm(lwage ~ educ+exper+expersq+imr, data=subset(mroz, inlf==1))
#   # delta <- imr*(imr+zg); sigma^2 = e'e/n_sel + mean(delta)*b_imr^2; rho = b_imr/sigma
#
# (sampleSelection could not be installed in-CI — its systemfit/VGAM/car deps do
#  not build headless — so the point estimates are reproduced by the identical
#  base-R Heckit procedure above, which yields sampleSelection::heckit's numbers.)
# =============================================================================

# Two-step (base-R heckit) reference values.
const HECK_GAMMA = [0.2700736, -0.0120236, 0.1309040, 0.1233472,
                    -0.0018871, -0.0528524, -0.8683247, 0.0360056]   # selection
const HECK_BETA  = [-0.5781023, 0.1090655, 0.0438873, -0.0008591]    # outcome (educ,exper,expersq)
const HECK_SIGMA = 0.6636287
const HECK_RHO   = 0.0486136
const HECK_LAMBDA = 0.0322614   # = rho*sigma = coefficient on the Mills ratio

function _mroz_design()
    d = load_example(:mroz)
    n = d.N_obs
    inlf  = d[:, "inlf"]
    lwage = d[:, "lwage"]
    X = hcat(ones(n), d[:, "educ"], d[:, "exper"], d[:, "expersq"])
    Z = hcat(ones(n), d[:, "nwifeinc"], d[:, "educ"], d[:, "exper"],
             d[:, "expersq"], d[:, "age"], d[:, "kidslt6"], d[:, "kidsge6"])
    on = ["const", "educ", "exper", "expersq"]
    sn = ["const", "nwifeinc", "educ", "exper", "expersq", "age", "kidslt6", "kidsge6"]
    (; d, n, inlf, lwage, X, Z, on, sn)
end

@testset "EV-18 Heckman selection model" begin

    @testset "load_example(:mroz)" begin
        d = load_example(:mroz)
        @test d isa CrossSectionData
        @test d.N_obs == 753
        @test d.n_vars == 22
        # lwage / wage are NaN for the 325 non-participants.
        # T159: exact-count pins (isfinite is the classifier, not the guard).
        @test count(isfinite, d[:, "lwage"]) == 428
        @test count(!isfinite, d[:, "lwage"]) == 325
        @test sum(d[:, "inlf"]) == 428
        @test occursin("Mroz", desc(d))
        @test :mroz1987 in d.source_refs
    end

    @testset "Two-step Heckit — oracle match (Wooldridge Ex 17.5)" begin
        s = _mroz_design()
        m = estimate_heckman(s.lwage, s.X, s.inlf, s.Z; method=:two_step,
                             outcome_names=s.on, select_names=s.sn)
        @test m isa HeckmanModel
        @test m.method === :two_step
        @test m.n_selected == 428
        @test m.n_total == 753
        # Selection (probit) coefficients.
        @test m.gamma ≈ HECK_GAMMA atol=1e-4
        # Outcome coefficients [const, educ, exper, expersq].
        @test m.beta ≈ HECK_BETA atol=1e-4
        @test m.sigma ≈ HECK_SIGMA atol=1e-4
        @test m.rho ≈ HECK_RHO atol=1e-4
        @test m.lambda ≈ HECK_LAMBDA atol=1e-4
        @test m.converged
    end

    @testset "sigma^2 / rho closed-form recovery" begin
        s = _mroz_design()
        m = estimate_heckman(s.lwage, s.X, s.inlf, s.Z; method=:two_step)
        # Reconstruct sigma^2 = e'e/n_sel + mean(delta)*beta_lambda^2, rho = beta_lambda/sigma
        # independently from the fitted Mills ratio and outcome regression.
        sel = findall(==(1.0), s.inlf)
        Xs = s.X[sel, :]; ys = s.lwage[sel]
        W = hcat(Xs, m.mills)
        bstar = W \ ys
        resid = ys .- W * bstar
        blam = bstar[end]
        # zg over selected obs from the fitted probit index.
        zg_s = (s.Z * m.gamma)[sel]
        delta = m.mills .* (m.mills .+ zg_s)
        sig2 = dot(resid, resid) / length(ys) + mean(delta) * blam^2
        @test sqrt(sig2) ≈ m.sigma atol=1e-8
        @test blam / sqrt(sig2) ≈ m.rho atol=1e-8
        @test blam ≈ m.lambda atol=1e-10
        @test all(0 .< delta .< 1)          # delta_i ∈ (0,1)
    end

    @testset "Greene corrected covariance ≠ naive OLS, and is PD" begin
        s = _mroz_design()
        m = estimate_heckman(s.lwage, s.X, s.inlf, s.Z; method=:two_step)
        # Greene-corrected covariance must be symmetric PD.
        V = m.vcov_beta
        @test issymmetric(Symmetric(V))
        @test minimum(eigvals(Symmetric(V))) > 0
        # Naive second-stage OLS SE on the Mills coefficient.
        sel = findall(==(1.0), s.inlf)
        Xs = s.X[sel, :]; ys = s.lwage[sel]
        W = hcat(Xs, m.mills)
        bstar = W \ ys; resid = ys .- W * bstar
        s2 = dot(resid, resid) / (length(ys) - size(W, 2))
        Vn = s2 * inv(W'W)
        naive_lambda_se = sqrt(Vn[end, end])
        # The correction is ACTIVE (not a stub): corrected λ SE differs from naive OLS.
        @test abs(m.lambda_se - naive_lambda_se) > 1e-4
        @test m.lambda_se > 0
    end

    @testset "Two-step λ t-test — H0: no selection" begin
        s = _mroz_design()
        m = estimate_heckman(s.lwage, s.X, s.inlf, s.Z; method=:two_step)
        tstat = m.lambda / m.lambda_se
        # On Mroz the selection term is small and insignificant (rho ≈ 0.05):
        # positive point estimate, |t| well under 1 (H0 not rejected).
        @test m.lambda > 0
        @test 0 < tstat < 1
    end

    @testset "FIML MLE — improves the two-step and matches its own optimum" begin
        s = _mroz_design()
        mt = estimate_heckman(s.lwage, s.X, s.inlf, s.Z; method=:two_step)
        mm = estimate_heckman(s.lwage, s.X, s.inlf, s.Z; method=:mle)
        @test mm.method === :mle
        @test mm.converged
        # Two-step Heckit is non-MLE ⇒ loglik/aic/bic are NaN; FIML loglik ≥ two-step profile ll.
        @test isnan(mt.loglik) && isnan(mt.aic) && isnan(mt.bic)
        sel_m = findall(==(1.0), s.inlf)
        uns_m = findall(==(0.0), s.inlf)
        par_ts = vcat(mt.gamma, mt.beta, log(mt.sigma), atanh(mt.rho))
        ll_2step_profile = -MacroEconometricModels._heckman_negll(
            par_ts, s.Z[sel_m, :], s.X[sel_m, :], s.lwage[sel_m], s.Z[uns_m, :])
        @test mm.loglik ≥ ll_2step_profile - 1e-6
        @test mm.loglik ≈ -832.8851 atol=1e-2
        # Estimates stay close to the two-step (small rho ⇒ near-collinear).
        @test mm.beta ≈ mt.beta atol=0.05
        @test mm.gamma ≈ mt.gamma atol=0.01
        @test mm.sigma ≈ mt.sigma atol=0.02
        @test 0 ≤ mm.rho < 0.1
        # MLE delivers rho/sigma standard errors directly (two-step does not).
        # T159: positivity is the pin on all three SEs (already strong).
        @test isfinite(mm.rho_se) && mm.rho_se > 0
        @test isfinite(mm.sigma_se) && mm.sigma_se > 0
        @test isfinite(mm.lambda_se) && mm.lambda_se > 0  # T159: (see above)
        @test isnan(mt.rho_se) && isnan(mt.sigma_se)   # two-step: not identified directly
    end

    @testset "Simulated selection DGP — parameter recovery" begin
        # Bespoke design (exclusion restriction + σ=1.5): dgp_cross_section
        # :heckman has neither, so this simulator stays inline with an explicit rng.
        rng = Random.Xoshiro(20260717)
        n = 6000
        z2 = randn(rng, n); x2 = randn(rng, n)
        Z = hcat(ones(n), z2, x2)          # z2 is the exclusion restriction
        X = hcat(ones(n), x2)
        gam = [0.3, 0.8, 0.5]; bet = [1.0, 2.0]
        rho_true = 0.6; sig_true = 1.5
        L = [1.0 0.0; rho_true*sig_true sig_true*sqrt(1-rho_true^2)]
        e = randn(rng, n, 2) * L'
        u = e[:, 1]; eps2 = e[:, 2]
        d = Float64.((Z * gam .+ u) .> 0)
        y = X * bet .+ eps2
        y[d .== 0] .= NaN                   # unobserved outcome for non-selected
        mm = estimate_heckman(y, X, d, Z; method=:mle)
        @test mm.converged
        @test mm.rho ≈ rho_true atol=0.08
        @test mm.sigma ≈ sig_true atol=0.08
        @test mm.beta ≈ bet atol=0.08
        # Two-step recovers the same neighborhood.
        mt = estimate_heckman(y, X, d, Z; method=:two_step)
        @test mt.rho ≈ rho_true atol=0.12
        @test mt.beta ≈ bet atol=0.1
    end

    @testset "Exclusion-restriction warning (Z ⊆ span(X))" begin
        s = _mroz_design()
        # Z == X (up to intercept) ⇒ no exclusion restriction ⇒ @warn.
        @test_logs (:warn, r"no exclusion restriction") match_mode=:any estimate_heckman(
            s.lwage, s.X, s.inlf, s.X; method=:two_step)
        # A genuine exclusion (Z ⊋ X) must NOT warn about exclusion.
        @test_logs min_level=Logging.Warn estimate_heckman(
            s.lwage, s.X, s.inlf, s.Z; method=:two_step)
    end

    @testset "report / refs / StatsAPI" begin
        s = _mroz_design()
        m = estimate_heckman(s.lwage, s.X, s.inlf, s.Z; method=:two_step,
                             outcome_names=s.on, select_names=s.sn)
        io = IOBuffer(); show(io, m); str = String(take!(io))
        @test occursin("Heckman Selection Model", str)
        @test occursin("Selection equation", str)
        @test occursin("Outcome equation", str)
        @test occursin("no selection", str)          # two-step footer
        r = sprint(io -> refs(io, m))
        @test occursin("Heckman", r)
        @test occursin("Mroz", r) || occursin("1987", r)
        # StatsAPI
        @test StatsAPI.coef(m) === m.beta
        @test size(StatsAPI.vcov(m)) == (length(m.beta), length(m.beta))
        @test length(StatsAPI.stderror(m)) == length(m.beta)
        @test StatsAPI.nobs(m) == 428
        @test isnan(StatsAPI.loglikelihood(m)) && isnan(StatsAPI.aic(m)) && isnan(StatsAPI.bic(m))
        @test !occursin("Log-likelihood", str)
        @test !occursin("AIC / BIC", str)
        @test size(StatsAPI.confint(m)) == (length(m.beta), 2)
        # MLE report shows the Wald footer and finite loglik/AIC/BIC.
        mm = estimate_heckman(s.lwage, s.X, s.inlf, s.Z; method=:mle,
                             outcome_names=s.on, select_names=s.sn)
        @test StatsAPI.loglikelihood(mm) == mm.loglik && isfinite(mm.loglik)
        @test StatsAPI.aic(mm) ≈ -2 * mm.loglik + 2 * StatsAPI.dof(mm) atol=1e-8
        io2 = IOBuffer(); show(io2, mm); str2 = String(take!(io2))
        @test occursin("Wald", str2)
        @test occursin("Maximum likelihood", str2)
        @test occursin("Log-likelihood", str2)
    end

    @testset "Input validation & Float fallback" begin
        s = _mroz_design()
        @test_throws ArgumentError estimate_heckman(s.lwage, s.X, s.inlf, s.Z; method=:bogus)
        # Non-binary selection indicator.
        bad = copy(s.inlf); bad[1] = 2.0
        @test_throws ArgumentError estimate_heckman(s.lwage, s.X, bad, s.Z)
        # Mismatched rows.
        @test_throws ArgumentError estimate_heckman(s.lwage, s.X[1:100, :], s.inlf, s.Z)
        # Int selection indicator (Float fallback path).
        di = Int.(s.inlf)
        m = estimate_heckman(s.lwage, s.X, di, s.Z; method=:two_step)
        @test m.beta ≈ HECK_BETA atol=1e-4
    end

    @testset "RPT-02 (#972) Heckman depvar & conf_level display" begin
        rng = Xoshiro(97207)
        n = 160
        x1 = randn(rng, n)
        z_h = randn(rng, n)
        d_h = Float64.((0.3 .+ 0.9 .* z_h .+ 0.3 .* x1 .+ randn(rng, n)) .> 0.0)
        y_h = ifelse.(d_h .== 1.0, 1.0 .+ 0.8 .* x1 .+ 0.5 .* randn(rng, n), NaN)
        X_h = hcat(ones(n), x1)
        Z_h = hcat(ones(n), z_h, x1)
        m_hk = estimate_heckman(y_h, X_h, d_h, Z_h; outcome_names=["const", "x1"],
                                select_names=["const", "z", "x1"], depvar="lwage")
        @test m_hk.depvar == "lwage"
        s_hk = sprint(show, m_hk)
        @test occursin("lwage", s_hk) && occursin("Wald χ²(1)", s_hk)
        @test occursin("95% CI Low", sprint(io -> show(io, m_hk; conf_level=0.95)))
    end

    @testset "Wave 7A: Heckman :twostep alias, all-selected guard, unselected NaN X, OOS predict" begin
        s = _mroz_design()
        m_ts = estimate_heckman(s.lwage, s.X, s.inlf, s.Z; method=:two_step)
        m_al = estimate_heckman(s.lwage, s.X, s.inlf, s.Z; method=:twostep)
        @test m_al.method === :two_step
        @test m_al.beta ≈ m_ts.beta atol=1e-12

        # All-selected indicator must throw ArgumentError (no unselected observations)
        @test_throws ArgumentError estimate_heckman(
            fill(1.0, length(s.inlf)), s.X, ones(length(s.inlf)), s.Z)

        # NaN in unselected rows of X must be tolerated (outcome design only observed for d==1)
        X_nan = copy(s.X)
        X_nan[s.inlf .== 0.0, 2] .= NaN
        m_nan = estimate_heckman(s.lwage, X_nan, s.inlf, s.Z; method=:two_step)
        @test m_nan.beta ≈ m_ts.beta atol=1e-12

        # Out-of-sample predict(m, X_new)
        X_new = s.X[1:10, :]
        @test StatsAPI.predict(m_ts, X_new) ≈ X_new * coef(m_ts) atol=1e-12
        @test_throws ArgumentError StatsAPI.predict(m_ts, ones(5, 2))
    end

    @testset "AUD-W2: Heckman I2 matrix-free, unclamped β_λ², robust/cluster covariance" begin
        # 1. I2: Matrix-free _warn_no_exclusion allocates O(n k) instead of dense n×n (~32 MB at n=2000)
        rng = Xoshiro(110911)
        nb = 2000
        Xb = hcat(ones(nb), randn(rng, nb, 2))
        Zb = hcat(Xb, randn(rng, nb))
        MacroEconometricModels._warn_no_exclusion(Xb, Zb)
        alloc_ex = @allocated MacroEconometricModels._warn_no_exclusion(Xb, Zb)
        @test alloc_ex < 2_000_000

        # 2. B10: Unclamped β_λ² in two-step Q_feedback when |β_λ / σ| > 1
        rng = Xoshiro(110912)
        n_ex = 120
        x_ex = randn(rng, n_ex)
        z_ex = randn(rng, n_ex)
        d_ex = Float64.((0.2 .+ 0.9 .* z_ex .+ 0.3 .* x_ex .+ randn(rng, n_ex)) .> 0.0)
        X_ex = hcat(ones(n_ex), x_ex)
        Z_ex = hcat(ones(n_ex), z_ex, x_ex)
        pr_ex = estimate_probit(d_ex, Z_ex)
        lam_true = MacroEconometricModels._mills.(Z_ex * pr_ex.beta)
        # Construct outcome with large Mills slope β_λ = 5.0 and tiny noise so β_λ / σ > 1
        sel_ex = findall(==(1.0), d_ex)
        y_ex = fill(NaN, n_ex)
        y_ex[sel_ex] .= 1.0 .+ 0.5 .* x_ex[sel_ex] .+ 5.0 .* lam_true[sel_ex] .+ 0.1 .* randn(rng, length(sel_ex))
        m_hi = estimate_heckman(y_ex, X_ex, d_ex, Z_ex; method=:two_step)
        @test abs(m_hi.lambda) > m_hi.sigma    # Triggers ρ clamping
        # Exact Greene formula with unclamped β_λ² feedback
        W_ex = hcat(X_ex[sel_ex, :], m_hi.mills)
        zg_ex = Z_ex[sel_ex, :] * m_hi.gamma
        del_ex = m_hi.mills .* (m_hi.mills .+ zg_ex)
        WtW_inv = inv(W_ex' * W_ex)
        WtDZ = W_ex' * Diagonal(del_ex) * Z_ex[sel_ex, :]
        Q_unclamped = (m_hi.lambda^2) * (WtDZ * m_hi.vcov_gamma * WtDZ')
        V_expected = WtW_inv * (m_hi.sigma^2 .* (W_ex' * W_ex .- (m_hi.rho^2) .* (W_ex' * Diagonal(del_ex) * W_ex)) .+ Q_unclamped) * WtW_inv
        @test vcov(m_hi) ≈ V_expected[1:2, 1:2] rtol=1e-10
        # Strictly larger than the old erroneously clamped ρ²σ² feedback
        Q_clamped = (m_hi.rho^2 * m_hi.sigma^2) * (WtDZ * m_hi.vcov_gamma * WtDZ')
        V_old = WtW_inv * (m_hi.sigma^2 .* (W_ex' * W_ex .- (m_hi.rho^2) .* (W_ex' * Diagonal(del_ex) * W_ex)) .+ Q_clamped) * WtW_inv
        @test m_hi.lambda_se > sqrt(V_old[3, 3]) + 1e-4

        # 3. H5: :cluster, :hc0, :hc1, :ols covariance on both :two_step and :mle
        s = _mroz_design()
        n_m = length(s.inlf)
        cl_m = mod1.(1:n_m, 30)
        mt_mle = estimate_heckman(s.lwage, s.X, s.inlf, s.Z; method=:two_step, cov_type=:mle)
        mt_ols = estimate_heckman(s.lwage, s.X, s.inlf, s.Z; method=:two_step, cov_type=:ols)
        mt_hc0 = estimate_heckman(s.lwage, s.X, s.inlf, s.Z; method=:two_step, cov_type=:hc0)
        mt_cl  = estimate_heckman(s.lwage, s.X, s.inlf, s.Z; method=:two_step, cov_type=:cluster, clusters=cl_m)
        @test vcov(mt_mle) ≈ vcov(mt_ols) atol=1e-12
        @test !isapprox(vcov(mt_cl), vcov(mt_mle); rtol=1e-4)
        @test all(isfinite, stderror(mt_hc0)) && all(>(0.0), stderror(mt_hc0))
        @test all(isfinite, stderror(mt_cl)) && all(>(0.0), stderror(mt_cl))

        mm_mle = estimate_heckman(s.lwage, s.X, s.inlf, s.Z; method=:mle, cov_type=:mle)
        mm_hc1 = estimate_heckman(s.lwage, s.X, s.inlf, s.Z; method=:mle, cov_type=:hc1)
        mm_cl  = estimate_heckman(s.lwage, s.X, s.inlf, s.Z; method=:mle, cov_type=:cluster, clusters=cl_m)
        @test coef(mm_cl) ≈ coef(mm_mle) atol=1e-12
        @test !isapprox(vcov(mm_cl), vcov(mm_mle); rtol=1e-4)
        @test !isapprox(vcov(mm_hc1), vcov(mm_mle); rtol=1e-4)
        @test isfinite(mm_cl.rho_se) && mm_cl.rho_se > 0 && isfinite(mm_cl.sigma_se) && mm_cl.sigma_se > 0

        # Validation guards for :cluster
        @test_throws ArgumentError estimate_heckman(s.lwage, s.X, s.inlf, s.Z; cov_type=:cluster)
        @test_throws ArgumentError estimate_heckman(s.lwage, s.X, s.inlf, s.Z; cov_type=:cluster, clusters=ones(Int, n_m))
        @test_throws ArgumentError estimate_heckman(s.lwage, s.X, s.inlf, s.Z; cov_type=:bogus)

        # EMP-125: cov_type stored/displayed and two-step propagates Stage-1 probit non-convergence
        mt_hc1 = estimate_heckman(s.lwage, s.X, s.inlf, s.Z; method=:two_step, cov_type=:hc1)
        @test mt_hc1.cov_type === :hc1
        @test occursin("Greene two-step (HC1", sprint(show, mt_hc1))
        mm_hc1_s = sprint(show, mm_hc1)
        @test occursin("HC1", mm_hc1_s)
        mt_nc = @test_logs (:warn, r"did not converge") estimate_heckman(
            s.lwage, s.X, s.inlf, s.Z; method=:two_step, max_iter=1)
        @test !mt_nc.converged
    end
end
