# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using Random
using LinearAlgebra
using Statistics
using Distributions

const MEM = MacroEconometricModels

@testset "NGID-01 Regression: q < n_angles, LewisTVV, VAR(p=2), n=4/5, Float32 & BigFloat" begin
    B3 = [1.0 0.35 -0.25; 0.20 1.05 0.40; -0.30 0.25 1.10]
    ep_t3 = rand(Xoshiro(9021), TDist(4.0), 450, 3) .* sqrt(2.0 / 4.0)
    Y_t3 = zeros(450, 3); u_t3 = ep_t3 * B3'
    for t in 2:450; Y_t3[t, :] = 0.3 .* Y_t3[t - 1, :] .+ u_t3[t, :]; end
    m_t3 = estimate_var(Y_t3, 1)

    sn_raw = SkewNormal(0.0, 1.0, 3.0)
    ep_sn3 = rand(Xoshiro(9055), sn_raw, 500, 3)
    u_sn3 = ep_sn3 * B3'
    Y_sn3 = zeros(500, 3)
    for t in 2:500; Y_sn3[t, :] = 0.3 .* Y_sn3[t - 1, :] .+ u_sn3[t, :]; end
    m_sn_base = estimate_var(Y_sn3, 1)
    m_sn3 = VARModel(m_sn_base.Y, m_sn_base.p, m_sn_base.B, u_sn3[2:end, :],
                     (u_sn3[2:end, :]' * u_sn3[2:end, :]) / (size(u_sn3, 1) - 1),
                     m_sn_base.aic, m_sn_base.bic, m_sn_base.hqic, m_sn_base.varnames)

    mask_orig = BitMatrix([false true true; false false true; false false false])
    m11 = BitMatrix([true false false; false false false; false false false])
    m12 = BitMatrix([false true false; false false false; false false false])
    m13 = BitMatrix([false false true; false false false; false false false])
    m_q2 = BitMatrix([false true true; false false false; false false false])
    perm_ref = [3, 1, 2]; signs_ref = [-1, 1, -1]; perm_flip = [2, 1, 3]

    # 1. Direct gimbal-lock m11 == m12 == m13 + m12 label invariance
    for (m_d, r_d) in ((m_t3, identify_student_t(m_t3; n_starts=2, tol=1e-11, seed=8)),
                       (m_sn3, identify_skew_normal(m_sn3; n_starts=2, tol=1e-11, seed=8)))
        ov11 = test_overidentification(m_d, r_d; restrictions=m11)
        ov12 = test_overidentification(m_d, r_d; restrictions=m12)
        ov13 = test_overidentification(m_d, r_d; restrictions=m13)
        @test isapprox(ov11.statistic, ov12.statistic; rtol=1e-5, atol=1e-6)
        @test isapprox(ov12.statistic, ov13.statistic; rtol=1e-5, atol=1e-6)
        @test isapprox(ov11.details[:wald_statistic], ov12.details[:wald_statistic]; rtol=1e-5, atol=1e-6)

        r_ref = label_shocks(r_d; by=:reference, B_ref=r_d.B0[:, perm_ref] .* signs_ref')
        S_rest = Int.(sign.(r_d.B0[:, perm_flip]))
        r_rest = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
            label_shocks(r_d; by=:restrictions, restrictions=S_rest)
        end
        p_rest = [argmax([abs(dot(r_rest.Q[:, j], r_d.Q[:, k])) for k in 1:3]) for j in 1:3]

        for (r_lab, p_lab) in ((r_ref, perm_ref), (r_rest, p_rest))
            ov_p = test_overidentification(m_d, r_lab; restrictions=m12[:, p_lab])
            ov_s = test_overidentification(m_d, r_lab; restrictions=m12)
            @test isapprox(ov_p.statistic, ov12.statistic; rtol=1e-5, atol=1e-6)
            @test isapprox(ov_s.statistic, ov12.statistic; rtol=1e-5, atol=1e-6)
            @test isapprox(ov_p.details[:wald_statistic], ov12.details[:wald_statistic]; rtol=1e-5, atol=1e-6)
            @test isapprox(ov_s.details[:wald_statistic], ov12.details[:wald_statistic]; rtol=1e-5, atol=1e-6)
        end
    end

    # 2. LewisTVVResult _vec_B0_vcov, test_overidentification, & 2-col-flipped identity label_shocks
    Lm_s = Matrix(MEM.safe_cholesky(m_t3.Sigma))
    θ_sib = [0.25, -0.15, 0.30]
    Q_sib = MEM._givens_to_orthogonal(θ_sib, 3)
    B0_sib = Lm_s * Q_sib
    V_ang_sib = [0.02 0.004 -0.003; 0.004 0.03 0.005; -0.003 0.005 0.025]
    se_sib, _ = MEM._delta_B0_se(θ_sib, V_ang_sib, a -> Lm_s * MEM._givens_to_orthogonal(a, 3), 3)
    gmm_s = NonGaussianGMMResult{Float64}(
        B0_sib, Q_sib, θ_sib, V_ang_sib, se_sib, 1.0, 0.5, :both, :two_step,
        zeros(450, 3), m_t3.varnames, ["Shock $j" for j in 1:3])

    tvv_s = LewisTVVResult{Float64}(
        B0_sib, Q_sib, θ_sib, V_ang_sib, se_sib, 2.5, 0.4, 3, [1, 2, 3], :two_step,
        true, 10, false, 5.0, "converged", zeros(450, 3), m_t3.varnames, ["Shock $j" for j in 1:3])
    tvv_pres = label_shocks(tvv_s; by=:reference, B_ref=B0_sib[:, perm_ref] .* signs_ref')
    tvv_flip = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
        label_shocks(tvv_s; by=:reference, B_ref=B0_sib[:, perm_flip])
    end
    @test det(tvv_pres.Q) > 0 && det(tvv_flip.Q) < 0 && all(isnan, tvv_flip.theta)
    for rt in (tvv_s, tvv_pres, tvv_flip)
        VB_tvv = MEM._vec_B0_vcov(rt, m_t3)
        @test VB_tvv !== nothing
        @test maximum(abs.(reshape(sqrt.(diag(VB_tvv)), 3, 3) - rt.se)) < 1e-12
    end
    ov_tvv_j = test_overidentification(m_t3, tvv_s)
    @test ov_tvv_j.details[:method] === :hansen_j
    @test ov_tvv_j.details[:lags] == [1, 2, 3]
    @test isapprox(ov_tvv_j.statistic, 2.5)
    ov_tvv0 = test_overidentification(m_t3, tvv_s; restrictions=mask_orig)
    ov_tvvp = test_overidentification(m_t3, tvv_pres; restrictions=mask_orig[:, perm_ref])
    ov_tvvf = test_overidentification(m_t3, tvv_flip; restrictions=mask_orig[:, perm_flip])
    @test isapprox(ov_tvv0.statistic, ov_tvvp.statistic; atol=1e-10)
    @test isapprox(ov_tvv0.statistic, ov_tvvf.statistic; atol=1e-10)

    θ_2flip = [2.8, 0.2, 0.3]
    Q_2flip_raw = MEM._givens_to_orthogonal(θ_2flip, 3)
    D_2flip = Diagonal([-1.0, -1.0, 1.0])
    Q_2flip = Q_2flip_raw * D_2flip
    B0_2flip = Lm_s * Q_2flip
    se_2flip, _ = MEM._delta_B0_se(θ_2flip, V_ang_sib,
                                   a -> Lm_s * MEM._givens_to_orthogonal(a, 3) * D_2flip, 3)
    gmm_2f = NonGaussianGMMResult{Float64}(
        B0_2flip, Q_2flip, θ_2flip, V_ang_sib, se_2flip, 1.0, 0.5, :both, :two_step,
        zeros(450, 3), m_t3.varnames, ["Shock $j" for j in 1:3])
    gmm_2f_id = label_shocks(gmm_2f; by=:reference, B_ref=B0_2flip)
    @test maximum(abs.(reshape(sqrt.(diag(MEM._vec_B0_vcov(gmm_2f_id, m_t3))), 3, 3) - gmm_2f_id.se)) < 1e-12
    tvv_2f = LewisTVVResult{Float64}(
        B0_2flip, Q_2flip, θ_2flip, V_ang_sib, se_2flip, 2.5, 0.4, 3, [1, 2, 3], :two_step,
        true, 10, false, 5.0, "converged", zeros(450, 3), m_t3.varnames, ["Shock $j" for j in 1:3])
    tvv_2f_id = label_shocks(tvv_2f; by=:reference, B_ref=B0_2flip)
    @test maximum(abs.(reshape(sqrt.(diag(MEM._vec_B0_vcov(tvv_2f_id, m_t3))), 3, 3) - tvv_2f_id.se)) < 1e-12

    # 3. Non-ML test_overidentification at q = 1 (det preserved & flipped)
    B_ev = [1.0 0.35 -0.25; 0.20 1.05 0.40; -0.30 0.25 1.10]
    ep_ev = vcat(randn(Xoshiro(9881), 150, 3), randn(Xoshiro(9882), 150, 3) .* [1.0 2.0 3.0])
    Y_ev = zeros(300, 3); u_ev = ep_ev * B_ev'
    for t in 2:300; Y_ev[t, :] = 0.2 .* Y_ev[t - 1, :] .+ u_ev[t, :]; end
    m_ev = estimate_var(Y_ev, 1)
    s_ev = vcat(fill(-1.0, 150), fill(1.0, 149)) .+ 0.2 .* randn(Xoshiro(9883), size(m_ev.U, 1))
    rg_ev = identify_garch(m_ev; max_iter=50)
    @test maximum(abs.(reshape(sqrt.(diag(MEM._vec_B0_vcov(rg_ev, m_ev))), 3, 3) - rg_ev.se)) < 1e-12
    nonml_cases = (
        identify_external_volatility(m_ev, vcat(fill(1, 150), fill(2, 149)); regimes=2),
        identify_markov_switching(m_ev; n_regimes=2, n_starts=1, max_iter=25, rng=Xoshiro(9884)),
        identify_smooth_transition(m_ev, s_ev),
        rg_ev,
        gmm_s,
    )
    for r_nm in nonml_cases
        m_nm = (r_nm === gmm_s) ? m_t3 : m_ev
        r_nm_ref = label_shocks(r_nm; by=:reference, B_ref=r_nm.B0[:, perm_ref] .* signs_ref')
        r_nm_flip = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
            label_shocks(r_nm; by=:reference, B_ref=r_nm.B0[:, perm_flip])
        end
        o0 = test_overidentification(m_nm, r_nm; restrictions=m12)
        or = test_overidentification(m_nm, r_nm_ref; restrictions=m12[:, perm_ref])
        of = test_overidentification(m_nm, r_nm_flip; restrictions=m12[:, perm_flip])
        @test isapprox(o0.statistic, or.statistic; rtol=1e-5, atol=1e-6)
        @test isapprox(o0.statistic, of.statistic; rtol=1e-5, atol=1e-6)
        if haskey(o0.details, :wald_statistic)
            @test isapprox(o0.details[:wald_statistic], or.details[:wald_statistic]; rtol=1e-5, atol=1e-6)
            @test isapprox(o0.details[:wald_statistic], of.details[:wald_statistic]; rtol=1e-5, atol=1e-6)
        end
    end

    # 4. VAR(p=2), n=4, n=5, Float32 & BigFloat representative coverage (exhaustive sweeps in :slow)
    ep_p2 = rand(Xoshiro(9022), TDist(4.0), 300, 3) .* sqrt(2.0 / 4.0)
    Y_p2 = zeros(302, 3); u_p2 = vcat(zeros(2, 3), ep_p2) * B_ev'
    for t in 3:302; Y_p2[t, :] = 0.25 .* Y_p2[t - 1, :] .- 0.10 .* Y_p2[t - 2, :] .+ u_p2[t, :]; end
    m_p2 = estimate_var(Y_p2, 2)
    ep_p2_sn = rand(Xoshiro(9023), SkewNormal(0.0, 1.0, 3.0), 300, 3)
    Y_p2_sn = zeros(302, 3); u_p2_sn = vcat(zeros(2, 3), ep_p2_sn) * B_ev'
    for t in 3:302; Y_p2_sn[t, :] = 0.25 .* Y_p2_sn[t - 1, :] .- 0.10 .* Y_p2_sn[t - 2, :] .+ u_p2_sn[t, :]; end
    m_p2b = estimate_var(Y_p2_sn, 2)
    m_p2_sn = VARModel(m_p2b.Y, m_p2b.p, m_p2b.B, u_p2_sn[3:end, :],
                       (u_p2_sn[3:end, :]' * u_p2_sn[3:end, :]) / (size(u_p2_sn, 1) - 2),
                       m_p2b.aic, m_p2b.bic, m_p2b.hqic, m_p2b.varnames)
    for (dist_p2, md_p2) in ((:student_t, m_p2), (:skew_normal, m_p2_sn))
        rp2 = identify_nongaussian_ml(md_p2; distribution=dist_p2, n_starts=1, max_iter=120, seed=8)
        rp2_ref = label_shocks(rp2; by=:reference, B_ref=rp2.B0[:, perm_ref] .* signs_ref')
        VB_p2 = MEM._vec_B0_vcov(rp2_ref, md_p2)
        @test VB_p2 !== nothing
        @test maximum(abs.(reshape(sqrt.(diag(VB_p2)), 3, 3) - rp2_ref.se)) < 1e-10
        op1 = test_overidentification(md_p2, rp2; restrictions=m_q2)
        op2 = test_overidentification(md_p2, rp2_ref; restrictions=m_q2[:, perm_ref])
        @test isapprox(op1.statistic, op2.statistic; rtol=1e-5, atol=1e-6)
        @test isapprox(op1.details[:wald_statistic], op2.details[:wald_statistic]; rtol=1e-5, atol=1e-6)
    end

    B4 = [1.0 0.3 -0.2 0.15; 0.2 1.05 0.35 -0.1; -0.25 0.2 1.1 0.25; 0.1 -0.15 0.2 0.95]
    ep4 = rand(Xoshiro(9401), TDist(4.0), 300, 4) .* sqrt(2.0 / 4.0)
    Y4 = zeros(300, 4); u4 = ep4 * B4'
    for t in 2:300; Y4[t, :] = 0.25 .* Y4[t - 1, :] .+ u4[t, :]; end
    m4 = estimate_var(Y4, 1)
    perm4 = [3, 1, 4, 2]; signs4 = [-1, 1, 1, -1]
    mask4_q2 = BitMatrix([false true true false; false false false false;
                          false false false false; false false false false])
    r4 = identify_nongaussian_ml(m4; distribution=:student_t, n_starts=1, max_iter=120, seed=12)
    r4_ref = label_shocks(r4; by=:reference, B_ref=r4.B0[:, perm4] .* signs4')
    VB4 = MEM._vec_B0_vcov(r4_ref, m4)
    @test VB4 !== nothing && maximum(abs.(reshape(sqrt.(diag(VB4)), 4, 4) - r4_ref.se)) < 1e-10
    ov4_0 = test_overidentification(m4, r4; restrictions=mask4_q2)
    ov4_r = test_overidentification(m4, r4_ref; restrictions=mask4_q2[:, perm4])
    @test isapprox(ov4_0.statistic, ov4_r.statistic; rtol=1e-5, atol=1e-6)

    B5 = [1.0 0.2 -0.1 0.15 -0.1; 0.15 1.0 0.25 -0.1 0.2; -0.2 0.1 1.0 0.2 -0.15;
          0.1 -0.15 0.2 1.0 0.25; -0.1 0.2 -0.1 0.15 1.0]
    ep5 = rand(Xoshiro(9501), TDist(4.0), 300, 5) .* sqrt(2.0 / 4.0)
    Y5 = zeros(300, 5); u5 = ep5 * B5'
    for t in 2:300; Y5[t, :] = 0.25 .* Y5[t - 1, :] .+ u5[t, :]; end
    m5 = estimate_var(Y5, 1)
    perm5 = [3, 1, 5, 2, 4]; signs5 = [-1, 1, -1, 1, 1]
    mask5_q2 = falses(5, 5); mask5_q2[1, 2] = true; mask5_q2[2, 3] = true
    r5 = identify_nongaussian_ml(m5; distribution=:student_t, n_starts=1, max_iter=120, seed=11)
    r5_ref = label_shocks(r5; by=:reference, B_ref=r5.B0[:, perm5] .* signs5')
    VB5 = MEM._vec_B0_vcov(r5_ref, m5)
    @test VB5 !== nothing && maximum(abs.(reshape(sqrt.(diag(VB5)), 5, 5) - r5_ref.se)) < 1e-10
    ov5_0 = test_overidentification(m5, r5; restrictions=mask5_q2)
    ov5_r = test_overidentification(m5, r5_ref; restrictions=mask5_q2[:, perm5])
    @test isapprox(ov5_0.statistic, ov5_r.statistic; rtol=1e-5, atol=1e-6)

    m32 = VARModel(Float32.(m_t3.Y), m_t3.p, Float32.(m_t3.B), Float32.(m_t3.U),
                   Float32.(m_t3.Sigma), Float32(m_t3.aic), Float32(m_t3.bic),
                   Float32(m_t3.hqic), m_t3.varnames)
    m32_sn = VARModel(Float32.(m_sn3.Y), m_sn3.p, Float32.(m_sn3.B), Float32.(m_sn3.U),
                      Float32.(m_sn3.Sigma), Float32(m_sn3.aic), Float32(m_sn3.bic),
                      Float32(m_sn3.hqic), m_sn3.varnames)
    @test identify_fastica(m32; approach=:symmetric, seed=7) isa ICASVARResult{Float32}
    for (dist32, md32) in ((:student_t, m32), (:skew_normal, m32_sn))
        r32 = identify_nongaussian_ml(md32; distribution=dist32, n_starts=1, max_iter=120, seed=7)
        @test r32 isa NonGaussianMLResult{Float32} && all(isfinite, r32.se)
        r32_ref = label_shocks(r32; by=:reference, B_ref=r32.B0[:, perm_ref] .* Float32.(signs_ref'))
        VB32 = MEM._vec_B0_vcov(r32_ref, md32)
        @test VB32 !== nothing && maximum(abs.(reshape(sqrt.(diag(VB32)), 3, 3) - r32_ref.se)) < 1e-5
        ov32_1 = test_overidentification(md32, r32; restrictions=mask_orig)
        ov32_2 = test_overidentification(md32, r32_ref; restrictions=mask_orig[:, perm_ref])
        @test isapprox(ov32_1.details[:wald_statistic], ov32_2.details[:wald_statistic]; rtol=1e-4, atol=1e-4)
        @test isapprox(ov32_1.statistic, ov32_2.statistic; atol=5e-2)
    end
    @test MEM._re_loggamma(3.0f0, 2.0f0) isa Float32
    @test isapprox(MEM._re_loggamma(big(3.0), big(2.0)), big(MEM._re_loggamma(3.0, 2.0)); atol=1e-12)
end
