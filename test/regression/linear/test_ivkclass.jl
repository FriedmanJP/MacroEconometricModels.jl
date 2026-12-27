# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# EV-36 (#444) — IV k-class estimators: LIML / Fuller / generic k-class.
#
# Oracle discipline (three layers, no invented numerics):
#   (1) Analytic identities — k-class nests OLS (k=0) and 2SLS (k=1) exactly; κ̂ ≥ 1;
#       just-identified ⇒ κ̂ → 1 and LIML ≡ 2SLS; the (I − k·M_Z) closed form recomputed by an
#       INDEPENDENT route (literal n×n residual-maker) matches the implementation.
#   (2) Golden guard — method=:tsls reproduces the classic 2SLS path (also re-run test_iv.jl).
#   (3) Cross-implementation known values — Python `linearmodels` 7.0 `IVLIML` on a fixed-seed
#       over-identified DGP (n=500, 1 endogenous, 3 excluded instruments). linearmodels is a
#       live, verifiable external LIML/Fuller reference (Kevin Sheppard); the exact reference
#       call and the reproducible DGP are recorded below. (No external econometrics or R LIML
#       package builds in this environment; linearmodels is the named cross-impl oracle used.)

using Test
using MacroEconometricModels
using LinearAlgebra, Statistics, Random, Distributions, DelimitedFiles

# ---------------------------------------------------------------------------------------------
# Fixed over-identified DGP (must reproduce the CSV fed to linearmodels bit-for-bit).
#   rng = MersenneTwister(20240736); draws in order z1,z2,z3,w,u,v.
#   X = [const, w, xend]  (linearmodels param order: exog [const, w] then endog);  endogenous = col 3.
#   Z = [const, w, z1, z2, z3]  (5 instruments total ⇒ m = 5, q = 3 excluded).
# MersenneTwister is NOT stable across Julia versions, so the exact (y,w,xend,z1,z2,z3) that
# linearmodels saw is committed as fixtures_data/regression/reg_ev36.csv.
# ---------------------------------------------------------------------------------------------
function _ev36_dgp()
    d = readdlm(joinpath(TEST_ROOT, "fixtures_data", "regression", "reg_ev36.csv"), ',', Float64)
    n = size(d, 1)
    y = d[:, 1]; w = d[:, 2]; xend = d[:, 3]
    z1 = d[:, 4]; z2 = d[:, 5]; z3 = d[:, 6]
    X = hcat(ones(n), w, xend)
    Z = hcat(ones(n), w, z1, z2, z3)
    return y, X, Z
end

# Independent LIML κ̂ via the literal determinantal problem (different route than the
# Cholesky-whitened implementation): κ̂ = min generalized eigenvalue of (Ȳ'M_X1 Ȳ, Ȳ'M_Z Ȳ).
function _kappa_reference(y, X, Z, endog)
    n = length(y); k = size(X, 2)
    incl = setdiff(1:k, endog)
    X1 = X[:, incl]
    Ybar = hcat(y, X[:, endog])
    M(A) = I - A * (inv(A' * A) * A')
    B = Ybar' * M(X1) * Ybar
    W = Ybar' * M(Z) * Ybar
    minimum(real.(eigvals(B, W)))     # generalized eigenvalues, symmetric pencil
end

# Independent β̂(k) via the literal n×n residual-maker M_Z (different route than
# (1−k)X'X + k·X_hat'X used inside estimate_iv).
function _kclass_beta_reference(y, X, Z, kval)
    n = size(X, 1)
    MZ = I - Z * (inv(Z' * Z) * Z')
    A = X' * (I - kval * MZ) * X
    rhs = X' * (I - kval * MZ) * y
    A \ rhs
end

@testset "IV k-class: LIML / Fuller / generic k-class (EV-36)" begin

    y, X, Z = _ev36_dgp()
    endog = [3]

    # =========================================================================================
    # Layer 3 — cross-implementation known values from Python `linearmodels` 7.0.
    #
    #   import numpy as np; from linearmodels.iv import IVLIML
    #   exog=[const,w]; endog=xend; instr=[z1,z2,z3]      # same fixed-seed DGP above
    #   IVLIML(y, exog, endog, instr).fit(cov_type="unadjusted")     # LIML
    #   IVLIML(y, exog, endog, instr, fuller=1).fit(cov_type="unadjusted")  # Fuller(1)
    #
    # Reported (param order [const, w, xend]):
    #   LIML     κ̂ = 1.003189427028863
    #            β  = [0.9836179550694701, 0.3977326073891603, 2.0709576638448346]
    #            se = [0.03961384348770555, 0.04667028469402005, 0.048231649546826356]  (unadjusted, σ̂²=RSS/n)
    #   Fuller(1) κ = 1.001169225008661  ( = κ̂ − 1/(n−m) = 1.003189… − 1/495 )
    #            β  = [0.9836434156430230, 0.3968588790533110, 2.0725518949422500]
    #            se = [0.03957075624270732, 0.04658778430127276, 0.04807678903579573]  (unadjusted)
    # =========================================================================================
    @testset "LIML vs linearmodels (over-identified)" begin
        m = estimate_iv(y, X, Z; endogenous=endog, method=:liml, cov_type=:ols)
        @test isapprox(m.kappa_hat, 1.003189427028863; atol=1e-4)
        @test isapprox(m.kclass_k, m.kappa_hat; atol=0)            # LIML: k == κ̂ exactly
        @test isapprox(m.beta, [0.9836179550694701, 0.3977326073891603, 2.0709576638448346]; atol=1e-4)
        # Debiased (s² = RSS/(n-k)) scaling of linearmodels unadjusted SEs (EMP-119)
        se_lm = sqrt(500 / 497) .* [0.03961384348770555, 0.04667028469402005, 0.048231649546826356]
        @test isapprox(sqrt.(diag(m.vcov_mat)), se_lm; atol=2e-4)
    end

    @testset "Fuller(1) vs linearmodels (over-identified)" begin
        m = estimate_iv(y, X, Z; endogenous=endog, method=:fuller, fuller_a=1.0, cov_type=:ols)
        # k = κ̂ − a/(n−m), m = size(Z,2) = 5 total instruments.
        @test isapprox(m.kclass_k, m.kappa_hat - 1.0 / (500 - 5); atol=1e-12)
        @test isapprox(m.kclass_k, 1.001169225008661; atol=1e-4)
        @test isapprox(m.beta, [0.9836434156430230, 0.3968588790533110, 2.0725518949422500]; atol=1e-4)
        se_f = sqrt(500 / 497) .* [0.03957075624270732, 0.04658778430127276, 0.04807678903579573]
        @test isapprox(sqrt.(diag(m.vcov_mat)), se_f; atol=2e-4)
    end

    # =========================================================================================
    # Layer 1 — analytic identities.
    # =========================================================================================
    @testset "k-class nests OLS (k=0) and 2SLS (k=1)" begin
        # k = 0  ⇒  OLS on X (ignores instruments): matches estimate_reg exactly.
        m0 = estimate_iv(y, X, Z; endogenous=endog, method=:kclass, k=0.0, cov_type=:ols)
        ols = estimate_reg(y, X; cov_type=:ols)
        @test isapprox(m0.beta, ols.beta; atol=1e-9)
        @test isapprox(m0.kclass_k, 0.0; atol=0)
        @test m0.kappa_hat === nothing                            # no κ̂ for generic k-class

        # k = 1  ⇒  2SLS: matches the classic :tsls path.
        m1 = estimate_iv(y, X, Z; endogenous=endog, method=:kclass, k=1.0, cov_type=:ols)
        tsls = estimate_iv(y, X, Z; endogenous=endog, method=:tsls, cov_type=:ols)
        @test isapprox(m1.beta, tsls.beta; atol=1e-8)
    end

    @testset "κ̂ ≥ 1 and independent-route recomputation" begin
        m = estimate_iv(y, X, Z; endogenous=endog, method=:liml)
        @test m.kappa_hat >= 1.0
        # κ̂ from a literal generalized-eigenvalue route (not the whitened one in the impl).
        @test isapprox(m.kappa_hat, _kappa_reference(y, X, Z, endog); atol=1e-8)
        # β̂(κ̂) from the literal n×n M_Z route.
        @test isapprox(m.beta, _kclass_beta_reference(y, X, Z, m.kappa_hat); atol=1e-8)
        # generic k: β̂(k) closed form recomputed independently.
        for kv in (0.3, 0.75, 0.95, 1.05, 1.2)
            mk = estimate_iv(y, X, Z; endogenous=endog, method=:kclass, k=kv)
            @test isapprox(mk.beta, _kclass_beta_reference(y, X, Z, kv); atol=1e-8)
        end
    end

    @testset "just-identified ⇒ κ̂ = 1 and LIML ≡ 2SLS" begin
        # One excluded instrument for one endogenous regressor ⇒ exactly identified.
        Zjust = hcat(ones(500), X[:, 2], Z[:, 3])          # [const, w, z1]
        ml = estimate_iv(y, X, Zjust; endogenous=endog, method=:liml)          # default :hc1
        ts = estimate_iv(y, X, Zjust; endogenous=endog, method=:tsls)          # default :hc1
        @test isapprox(ml.kappa_hat, 1.0; atol=1e-6)
        @test isapprox(ml.beta, ts.beta; atol=1e-8)                            # coefficients
        @test isapprox(sqrt.(diag(ml.vcov_mat)), sqrt.(diag(ts.vcov_mat)); atol=1e-6)  # SEs (hc1)
    end

    # =========================================================================================
    # Structural property — Fuller's k may fall BELOW 1 and must NOT be clamped (Fuller 1977).
    # =========================================================================================
    @testset "Fuller k not clamped below 1" begin
        # On the main DGP, a=4 gives k = κ̂ − 4/(n−m) = 1.003189… − 4/495 ≈ 0.9951 < 1.
        m = estimate_iv(y, X, Z; endogenous=endog, method=:fuller, fuller_a=4.0)
        @test isapprox(m.kclass_k, m.kappa_hat - 4.0 / (500 - 5); atol=1e-12)
        @test m.kclass_k < 1.0                                    # NOT clamped to [1, ∞)
    end

    # =========================================================================================
    # HC-robust covariance path reduces to 2SLS at k=1 (WX-sandwich, golden-consistent).
    # =========================================================================================
    @testset "robust k-class VCV at k=1 matches 2SLS" begin
        for ct in (:hc0, :hc1, :hc2, :hc3)
            mk = estimate_iv(y, X, Z; endogenous=endog, method=:kclass, k=1.0, cov_type=ct)
            ts = estimate_iv(y, X, Z; endogenous=endog, method=:tsls, cov_type=ct)
            @test isapprox(mk.vcov_mat, ts.vcov_mat; atol=1e-8)
        end
    end

    # =========================================================================================
    # Reporting / refs / validation.
    # =========================================================================================
    @testset "report / refs render for k-class" begin
        m = estimate_iv(y, X, Z; endogenous=endog, method=:liml)
        io = IOBuffer()
        @test (show(io, m); true)
        s = String(take!(io))
        @test occursin("κ̂", s) || occursin("LIML", s)            # κ̂ line present
        @test occursin("Anderson LR", s)
        rio = IOBuffer()
        @test (refs(rio, m); true)
        rs = String(take!(rio))
        @test occursin("Fuller", rs) || occursin("Anderson", rs)  # k-class references surfaced
        # Anderson LR statistic value: n·ln(κ̂).
        @test m.kappa_hat > 1.0
    end

    @testset "input validation" begin
        @test_throws ArgumentError estimate_iv(y, X, Z; endogenous=endog, method=:bogus)
        @test_throws ArgumentError estimate_iv(y, X, Z; endogenous=endog, method=:kclass)  # k required
    end

    @testset "Float32 path" begin
        m = estimate_iv(Float32.(y), Float32.(X), Float32.(Z); endogenous=endog, method=:liml)
        @test eltype(m.beta) == Float32
        @test m.kappa_hat >= 1.0f0
    end

    @testset "RL-H1: Kleibergen-Paap rk Wald F (rank-1 2-endog & HC2/HC3)" begin
        rng = Xoshiro(11034)
        n_kp = 600
        z1 = randn(rng, n_kp); z2 = randn(rng, n_kp)
        v1 = randn(rng, n_kp); v2 = randn(rng, n_kp)
        # Rank-1 first stage: both endogenous variables load on (z1 + z2) only!
        x1 = z1 .+ z2 .+ v1
        x2 = 2.0 .* z1 .+ 2.0 .* z2 .+ v2
        y_kp = 1.0 .+ x1 .- 0.5 .* x2 .+ 0.4 .* (v1 .+ v2) .+ randn(rng, n_kp)
        X_kp = hcat(ones(n_kp), x1, x2)
        Z_kp = hcat(ones(n_kp), z1, z2)
        m_r1 = estimate_iv(y_kp, X_kp, Z_kp; endogenous=[2, 3], cov_type=:hc1)
        @test m_r1.kleibergen_paap_f < 5.0
        @test isapprox(m_r1.kleibergen_paap_f, m_r1.cragg_donald_f; atol=0.75)

        # Full-rank 2-endog first stage: KP F is strongly > 20
        x1_s = 1.0 .* z1 .+ v1
        x2_s = 1.0 .* z2 .+ v2
        X_s = hcat(ones(n_kp), x1_s, x2_s)
        m_fr = estimate_iv(y_kp, X_s, Z_kp; endogenous=[2, 3], cov_type=:hc1)
        @test m_fr.kleibergen_paap_f > 20.0

        # HC0 / HC2 / HC3 leverage distinction (strict ordering: hc3 < hc2 < hc0)
        kp0 = MacroEconometricModels._kleibergen_paap_f(X_s, Z_kp, [2, 3]; cov_type=:hc0)
        kp2 = MacroEconometricModels._kleibergen_paap_f(X_s, Z_kp, [2, 3]; cov_type=:hc2)
        kp3 = MacroEconometricModels._kleibergen_paap_f(X_s, Z_kp, [2, 3]; cov_type=:hc3)
        @test kp3 < kp2 < kp0
    end

    @testset "RL-H5: LIML HC2/HC3 non-explosion & exact generic k-class OLS VCV" begin
        # 1. LIML HC2/HC3 must never explode (previously exploded 8.2e9x when κ̂ > 1)
        m_hc0 = estimate_iv(y, X, Z; endogenous=endog, method=:liml, cov_type=:hc0)
        m_hc2 = estimate_iv(y, X, Z; endogenous=endog, method=:liml, cov_type=:hc2)
        m_hc3 = estimate_iv(y, X, Z; endogenous=endog, method=:liml, cov_type=:hc3)
        se0 = stderror(m_hc0); se2 = stderror(m_hc2); se3 = stderror(m_hc3)
        @test all(isfinite, se2) && all(isfinite, se3)
        @test all(se3 .>= se2) && all(se2 .>= se0)
        @test all(se3 .< 2.0 .* se0)

        # Also test weak-instrument LIML where κ̂ is well above 1
        rng = Xoshiro(11035)
        nw = 200
        zw = randn(rng, nw, 4)
        vw = randn(rng, nw)
        xw = 0.08 .* zw[:, 1] .+ vw
        yw = 1.0 .+ 1.5 .* xw .+ 0.7 .* vw .+ randn(rng, nw)
        Xw = hcat(ones(nw), xw); Zw = hcat(ones(nw), zw)
        mw0 = MacroEconometricModels._suppress_warnings() do
            estimate_iv(yw, Xw, Zw; endogenous=[2], method=:liml, cov_type=:hc0)
        end
        mw3 = MacroEconometricModels._suppress_warnings() do
            estimate_iv(yw, Xw, Zw; endogenous=[2], method=:liml, cov_type=:hc3)
        end
        @test all(isfinite, stderror(mw3))
        @test all(stderror(mw3) .< 5.0 .* stderror(mw0))

        # 2. Generic k-class (k = 0.5, cov_type = :ols) matches exact σ² A⁻¹(W'W)A⁻¹ with s²=SSR/(n-k)
        kv = 0.5
        mk = estimate_iv(y, X, Z; endogenous=endog, method=:kclass, k=kv, cov_type=:ols)
        P_Z = Z * (Z' * Z \ Z')
        W_k = (1.0 - kv) .* X .+ kv .* (P_Z * X)
        A_k = X' * W_k
        Ainv = inv(A_k)
        s2_k = dot(residuals(mk), residuals(mk)) / (length(y) - size(X, 2))
        V_exact = s2_k .* (Ainv * (W_k' * W_k) * Ainv)
        @test mk.vcov_mat ≈ V_exact atol=1e-10
        @test !isapprox(mk.vcov_mat, s2_k .* Ainv; rtol=1e-3)

        # EMP-119: exact cov_type=:ols parity for k=0 (:ols), k=1 (:tsls), and k=κ̂ (:liml)
        m_ols_ref = estimate_reg(y, X; cov_type=:ols)
        m_k0 = estimate_iv(y, X, Z; endogenous=endog, method=:kclass, k=0.0, cov_type=:ols)
        @test stderror(m_k0) ≈ stderror(m_ols_ref) rtol=1e-8
        m_tsls_ref = estimate_iv(y, X, Z; endogenous=endog, method=:tsls, cov_type=:ols)
        m_k1 = estimate_iv(y, X, Z; endogenous=endog, method=:kclass, k=1.0, cov_type=:ols)
        @test stderror(m_k1) ≈ stderror(m_tsls_ref) rtol=1e-8
        m_liml_ref = estimate_iv(y, X, Z; endogenous=endog, method=:liml, cov_type=:ols)
        m_kk = estimate_iv(y, X, Z; endogenous=endog, method=:kclass, k=m_liml_ref.kappa_hat, cov_type=:ols)
        @test stderror(m_kk) ≈ stderror(m_liml_ref) rtol=1e-10
    end
end
