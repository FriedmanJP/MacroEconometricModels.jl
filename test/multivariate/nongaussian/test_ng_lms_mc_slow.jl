# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# :slow tier — heavy LMS Monte Carlo size/power & slope RMSE studies, plus
# exhaustive NGID-01 cross-product distribution × mask overidentification sweeps.

using Test
using MacroEconometricModels
using Random
using LinearAlgebra
using Statistics
using Distributions
using StatsAPI

const MEM = MacroEconometricModels
const _suppress_warnings = MEM._suppress_warnings

function _sim_lms_var1_t_slow(rng::AbstractRNG, T_obs::Int;
                              A1::Matrix{Float64}=[0.45 0.08 -0.05; -0.06 0.40 0.07; 0.04 -0.08 0.35],
                              c::Vector{Float64}=[0.1, -0.05, 0.08],
                              B::Matrix{Float64}=[1.0 0.0 0.0; -0.35 1.0 0.0; 0.22 -0.30 1.0],
                              sigma::Vector{Float64}=[1.1, 0.9, 1.25],
                              nu::Float64=5.0,
                              burn::Int=200)
    n = length(c)
    B0 = B * Diagonal(sigma)
    N = T_obs + burn
    Z = isinf(nu) ? randn(rng, N, n) : rand(rng, TDist(nu), N, n) ./ sqrt(nu / (nu - 2.0))
    Y = zeros(N, n)
    @inbounds for t in 2:N
        Y[t, :] .= c .+ A1 * Y[t - 1, :] .+ B0 * Z[t, :]
    end
    keep = (burn + 1):N
    (Y=Y[keep, :], B=B, sigma=sigma, B0=B0, A1=A1, c=c, Z=Z[keep, :])
end

function _sim_lms_var2_t_slow(rng::AbstractRNG, T_obs::Int;
                              A1::Matrix{Float64}=[0.45 0.12 -0.05; -0.08 0.40 0.10; 0.05 -0.10 0.35],
                              A2::Matrix{Float64}=[-0.15 0.05 0.04; 0.06 -0.12 -0.05; -0.04 0.08 -0.10],
                              c::Vector{Float64}=[0.2, -0.1, 0.15],
                              B_true::Matrix{Float64}=[1.0 0.25 -0.18; -0.30 1.0 0.22; 0.15 -0.28 1.0],
                              sigma_true::Vector{Float64}=[1.2, 0.85, 1.4],
                              nu::Float64=5.0,
                              burn::Int=200)
    n = length(c)
    B0_true = B_true * Diagonal(sigma_true)
    N = T_obs + burn
    Z = rand(rng, TDist(nu), N, n) ./ sqrt(nu / (nu - 2.0))
    Y = zeros(N, n)
    for t in 3:N
        Y[t, :] .= c + A1 * Y[t - 1, :] + A2 * Y[t - 2, :] + B0_true * Z[t, :]
    end
    keep = (burn + 1):N
    Pi_true = vcat(c', A1', A2')
    (Y=Y[keep, :], B_true=B_true, sigma_true=sigma_true, B0_true=B0_true,
     A1=A1, A2=A2, Pi_true=Pi_true, Z=Z[keep, :])
end

@testset "LMS & NGID-01 Heavy Monte Carlo & Stress Sweeps (:slow)" begin

    @testset "LMS Hypothesis Monte Carlo Size & Power (n=3, p=1, T=400)" begin
        _suppress_warnings() do
            n_mc_h0 = 30
            n_mc_bq = 20
            n_mc_h1 = 15
            h_rec = recursiveness_hypothesis(3)
            h_single = impact_zero_hypothesis(3, [(2, 3)])

            rej_w = 0; rej_lr = 0; rej_lm = 0; rej_single = 0
            for rep in 1:n_mc_h0
                sim = _sim_lms_var1_t_slow(Xoshiro(90340 + rep), 400)
                fit = estimate_lms_svar(sim.Y, 1; distributions=:student_t,
                                        method=:three_step, n_starts=1, seed=90440 + rep)
                test_svar_hypothesis(fit, h_rec; method=:wald).pvalue < 0.05 && (rej_w += 1)
                test_svar_hypothesis(fit, h_rec; method=:lr).pvalue   < 0.05 && (rej_lr += 1)
                test_svar_hypothesis(fit, h_rec; method=:lm).pvalue   < 0.05 && (rej_lm += 1)
                test_svar_hypothesis(fit, h_single; method=:wald).pvalue < 0.05 && (rej_single += 1)
            end
            size_cap = 0.18
            @test 0.0 <= rej_w / n_mc_h0 <= size_cap
            @test 0.0 <= rej_lr / n_mc_h0 <= size_cap
            @test 0.0 <= rej_lm / n_mc_h0 <= size_cap
            @test 0.0 <= rej_single / n_mc_h0 <= size_cap

            B_nontri = [1.0 0.35 -0.20; -0.25 1.0 0.25; 0.15 -0.30 1.0]
            Theta_LR = [1.6 0.0 0.0; -0.3 1.5 0.0; 0.2 -0.25 1.4]
            A1_bq = Matrix{Float64}(I, 3, 3) - B_nontri * MEM.robust_inv(Theta_LR)
            h_bq = long_run_hypothesis(3, [(1, 2)])
            rej_bq_w = 0; rej_bq_lr = 0
            for rep in 1:n_mc_bq
                sim = _sim_lms_var1_t_slow(Xoshiro(90540 + rep), 400; A1=A1_bq, B=B_nontri)
                fit = estimate_lms_svar(sim.Y, 1; distributions=:student_t,
                                        method=:full_ml, n_starts=1, seed=90640 + rep)
                test_svar_hypothesis(fit, h_bq; method=:wald).pvalue < 0.05 && (rej_bq_w += 1)
                test_svar_hypothesis(fit, h_bq; method=:lr).pvalue   < 0.05 && (rej_bq_lr += 1)
            end
            @test 0.0 <= rej_bq_w / n_mc_bq <= size_cap
            @test 0.0 <= rej_bq_lr / n_mc_bq <= size_cap

            B_h1 = [1.0 0.0 -0.5; -0.35 1.0 0.0; 0.22 -0.30 1.0]
            pow_w = 0; pow_lr = 0; pow_lm = 0
            for rep in 1:n_mc_h1
                sim = _sim_lms_var1_t_slow(Xoshiro(90740 + rep), 400; B=B_h1)
                fit = estimate_lms_svar(sim.Y, 1; distributions=:student_t,
                                        method=:three_step, n_starts=1, seed=90840 + rep)
                test_svar_hypothesis(fit, h_rec; method=:wald).pvalue < 0.05 && (pow_w += 1)
                test_svar_hypothesis(fit, h_rec; method=:lr).pvalue   < 0.05 && (pow_lr += 1)
                test_svar_hypothesis(fit, h_rec; method=:lm).pvalue   < 0.05 && (pow_lm += 1)
            end
            pow_floor = 0.80
            @test pow_w / n_mc_h1 >= pow_floor
            @test pow_lr / n_mc_h1 >= pow_floor
            @test pow_lm / n_mc_h1 >= pow_floor
        end
    end

    @testset "LMS VAR(2) Slope RMSE vs OLS Monte Carlo (n_mc=6)" begin
        _suppress_warnings() do
            n_mc = 6
            rmse_ols = 0.0
            rmse_3s = 0.0
            rmse_ml = 0.0
            for rep in 1:n_mc
                s_rep = _sim_lms_var2_t_slow(Xoshiro(90220 + rep), 400)
                m_rep = estimate_var(s_rep.Y, 2)
                r3_rep = estimate_lms_svar(m_rep; distributions=:student_t, method=:three_step,
                                           n_starts=3, seed=90230 + rep)
                r1_rep = estimate_lms_svar(m_rep; distributions=:student_t, method=:full_ml,
                                           n_starts=3, seed=90230 + rep)
                slopes_true = s_rep.Pi_true[2:end, :]
                rmse_ols += sum(abs2, m_rep.B[2:end, :] - slopes_true)
                rmse_3s += sum(abs2, r3_rep.Pi[2:end, :] - slopes_true)
                rmse_ml += sum(abs2, r1_rep.Pi[2:end, :] - slopes_true)
            end
            @test sqrt(rmse_3s / n_mc) < sqrt(rmse_ols / n_mc)
            @test sqrt(rmse_ml / n_mc) < sqrt(rmse_ols / n_mc)
        end
    end

    @testset "NGID-01 Exhaustive Distribution x Mask Overidentification Sweep" begin
        B3 = [1.0 0.35 -0.25; 0.20 1.05 0.40; -0.30 0.25 1.10]
        ep_t3 = rand(Xoshiro(9021), TDist(4.0), 450, 3) .* sqrt(2.0 / 4.0)
        Y_t3 = zeros(450, 3); u_t3 = ep_t3 * B3'
        for t in 2:450; Y_t3[t, :] = 0.3 .* Y_t3[t - 1, :] .+ u_t3[t, :]; end
        m_t3 = estimate_var(Y_t3, 1)

        d_mix3 = MixtureModel([Normal(-1.0, 0.5), Normal(2.0, 1.2)], [0.65, 0.35])
        ep_m3 = (rand(Xoshiro(9019), d_mix3, 400, 3) .- mean(d_mix3)) ./ std(d_mix3)
        Y_m3 = zeros(400, 3); u_m3 = ep_m3 * B3'
        for t in 2:400; Y_m3[t, :] = 0.3 .* Y_m3[t - 1, :] .+ u_m3[t, :]; end
        m_m3 = estimate_var(Y_m3, 1)

        mask_orig = BitMatrix([false true true; false false true; false false false])
        m_q2 = BitMatrix([false true true; false false false; false false false])
        perm_ref = [3, 1, 2]; signs_ref = [-1, 1, -1]

        # Extra q=2 masks on :pml and :mixture_normal_asym
        for (m_d, r_d) in ((m_t3, identify_pml(m_t3; tol=1e-11, seed=8)),
                           (m_m3, identify_mixture_normal(m_m3; asymmetric=true, tol=1e-11, max_iter=1000, seed=8)))
            r_ref = label_shocks(r_d; by=:reference, B_ref=r_d.B0[:, perm_ref] .* signs_ref')
            ov0 = test_overidentification(m_d, r_d; restrictions=m_q2)
            ov_p = test_overidentification(m_d, r_ref; restrictions=m_q2[:, perm_ref])
            ov_s = test_overidentification(m_d, r_ref; restrictions=m_q2)
            @test isapprox(ov_p.statistic, ov0.statistic; rtol=1e-5, atol=1e-6)
            @test isapprox(ov_s.statistic, ov0.statistic; rtol=1e-5, atol=1e-6)
        end

        # VAR(p=2) extra distributions
        ep_p2 = rand(Xoshiro(9022), TDist(4.0), 300, 3) .* sqrt(2.0 / 4.0)
        Y_p2 = zeros(302, 3); u_p2 = vcat(zeros(2, 3), ep_p2) * B3'
        for t in 3:302; Y_p2[t, :] = 0.25 .* Y_p2[t - 1, :] .- 0.10 .* Y_p2[t - 2, :] .+ u_p2[t, :]; end
        m_p2 = estimate_var(Y_p2, 2)
        for dist_p2 in (:pml, :mixture_normal, :mixture_normal_asym)
            rp2 = identify_nongaussian_ml(m_p2; distribution=dist_p2, n_starts=1, max_iter=120, seed=8)
            rp2_ref = label_shocks(rp2; by=:reference, B_ref=rp2.B0[:, perm_ref] .* signs_ref')
            VB_p2 = MEM._vec_B0_vcov(rp2_ref, m_p2)
            @test VB_p2 !== nothing
            @test maximum(abs.(reshape(sqrt.(diag(VB_p2)), 3, 3) - rp2_ref.se)) < 1e-10
            for qmask in (m_q2, mask_orig)
                op1 = test_overidentification(m_p2, rp2; restrictions=qmask)
                op2 = test_overidentification(m_p2, rp2_ref; restrictions=qmask[:, perm_ref])
                @test isapprox(op1.statistic, op2.statistic; rtol=1e-5, atol=1e-6)
            end
        end

        # n=4 & n=5 extra distributions
        B4 = [1.0 0.3 -0.2 0.15; 0.2 1.05 0.35 -0.1; -0.25 0.2 1.1 0.25; 0.1 -0.15 0.2 0.95]
        ep4 = rand(Xoshiro(9401), TDist(4.0), 300, 4) .* sqrt(2.0 / 4.0)
        Y4 = zeros(300, 4); u4 = ep4 * B4'
        for t in 2:300; Y4[t, :] = 0.25 .* Y4[t - 1, :] .+ u4[t, :]; end
        m4 = estimate_var(Y4, 1)
        perm4 = [3, 1, 4, 2]; signs4 = [-1, 1, 1, -1]
        mask4_q2 = BitMatrix([false true true false; false false false false;
                              false false false false; false false false false])
        for dist4 in (:pml, :mixture_normal_asym)
            r4 = identify_nongaussian_ml(m4; distribution=dist4, n_starts=1, max_iter=120, seed=12)
            r4_ref = label_shocks(r4; by=:reference, B_ref=r4.B0[:, perm4] .* signs4')
            ov4_0 = test_overidentification(m4, r4; restrictions=mask4_q2)
            ov4_r = test_overidentification(m4, r4_ref; restrictions=mask4_q2[:, perm4])
            @test isapprox(ov4_0.statistic, ov4_r.statistic; rtol=1e-5, atol=1e-6)
        end

        B5 = [1.0 0.2 -0.1 0.15 -0.1; 0.15 1.0 0.25 -0.1 0.2; -0.2 0.1 1.0 0.2 -0.15;
              0.1 -0.15 0.2 1.0 0.25; -0.1 0.2 -0.1 0.15 1.0]
        ep5 = rand(Xoshiro(9501), TDist(4.0), 300, 5) .* sqrt(2.0 / 4.0)
        Y5 = zeros(300, 5); u5 = ep5 * B5'
        for t in 2:300; Y5[t, :] = 0.25 .* Y5[t - 1, :] .+ u5[t, :]; end
        m5 = estimate_var(Y5, 1)
        perm5 = [3, 1, 5, 2, 4]; signs5 = [-1, 1, -1, 1, 1]
        mask5_q2 = falses(5, 5); mask5_q2[1, 2] = true; mask5_q2[2, 3] = true
        r5 = identify_nongaussian_ml(m5; distribution=:mixture_normal, n_starts=1, max_iter=120, seed=11)
        r5_ref = label_shocks(r5; by=:reference, B_ref=r5.B0[:, perm5] .* signs5')
        ov5_0 = test_overidentification(m5, r5; restrictions=mask5_q2)
        ov5_r = test_overidentification(m5, r5_ref; restrictions=mask5_q2[:, perm5])
        @test isapprox(ov5_0.statistic, ov5_r.statistic; rtol=1e-5, atol=1e-6)

        # Float32 extra distributions
        m32 = VARModel(Float32.(m_t3.Y), m_t3.p, Float32.(m_t3.B), Float32.(m_t3.U),
                       Float32.(m_t3.Sigma), Float32(m_t3.aic), Float32(m_t3.bic),
                       Float32(m_t3.hqic), m_t3.varnames)
        for dist32 in (:pml, :mixture_normal, :mixture_normal_asym)
            r32 = identify_nongaussian_ml(m32; distribution=dist32, n_starts=1, max_iter=120, seed=7)
            r32_ref = label_shocks(r32; by=:reference, B_ref=r32.B0[:, perm_ref] .* Float32.(signs_ref'))
            ov32_1 = test_overidentification(m32, r32; restrictions=mask_orig)
            ov32_2 = test_overidentification(m32, r32_ref; restrictions=mask_orig[:, perm_ref])
            @test isapprox(ov32_1.details[:wald_statistic], ov32_2.details[:wald_statistic]; rtol=1e-4, atol=1e-4)
        end
    end

end
