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

@testset "Non-Gaussian vcov Delta-Method & det(Q) < 0 Alignment" begin

    @testset "Non-Gaussian vcov shape" begin
        rng = Xoshiro(7026)
        Y = randn(rng, 80, 2)
        model = estimate_var(Y, 1)
        n = 2
        L = MEM.safe_cholesky(model.Sigma)
        n_angles = n * (n - 1) ÷ 2
        ndp = MEM._n_dist_params(:student_t) * n
        n_L = n * (n + 1) ÷ 2
        params = zeros(n_angles + ndp)
        vcov_mat, se_mat = MEM._nongaussian_vcov(params, model.U, L, n, :student_t)
        @test size(vcov_mat) == (n_angles + ndp + n_L, n_angles + ndp + n_L)
        @test size(se_mat) == (n, n)
        @test all(se_mat .>= 0)
        @test_throws ArgumentError MEM._nongaussian_vcov(params, model.U, L, n, :student_t; vcov_type=:invalid)

        # n == 1: Stage-1 Cholesky L_{11} uncertainty still propagates into se_B0 (MV3-H3)
        Y1 = randn(rng, 60, 1)
        m1 = estimate_var(Y1, 1)
        L1 = MEM.safe_cholesky(m1.Sigma)
        v1, se1 = MEM._nongaussian_vcov([0.5], m1.U, L1, 1, :student_t)
        @test size(v1) == (2, 2)
        @test se1[1, 1] > 0 && isfinite(se1[1, 1])
    end

    @testset "NGID-01 AC-1 & MV3-H3: full two-step (θ, vech(L)) delta-method se_B0" begin
        rng = Xoshiro(9011)
        B_true3 = [1.0 0.3 -0.2; 0.2 1.1 0.4; -0.1 0.3 0.9]
        Tobs = 300
        eps3 = rand(rng, TDist(5.0), Tobs, 3) .* sqrt(3.0 / 5.0)
        u3 = eps3 * B_true3'
        Y3 = zeros(Tobs, 3)
        for t in 2:Tobs
            Y3[t, :] = 0.4 .* Y3[t - 1, :] .+ u3[t, :]
        end
        m3 = estimate_var(Y3, 1)
        L3 = MEM.safe_cholesky(m3.Sigma)
        L3m = Matrix(L3)
        p_L3 = MEM._vech_lower(L3m)
        angles3 = [0.25, -0.35, 0.15]
        dp3 = fill(log(5.0 - 2.01), 3)
        p3 = vcat(angles3, dp3)
        x_sub3 = vcat(angles3, p_L3)
        sel3 = vcat(1:3, 7:12)

        for vt in (:hessian, :sandwich, :opg)
            vcov_mat, se_mat = MEM._nongaussian_vcov(p3, m3.U, L3, 3, :student_t; vcov_type=vt)
            @test size(vcov_mat) == (12, 12)
            V_sub = vcov_mat[sel3, sel3]
            J_B = MEM.ForwardDiff.jacobian(
                z -> vec(MEM._unpack_lower(view(z, 4:9), 3) * MEM._givens_to_orthogonal(view(z, 1:3), 3)),
                x_sub3)
            se_ref = reshape(sqrt.(max.(diag(J_B * V_sub * J_B'), 0.0)), 3, 3)
            @test maximum(abs.(se_mat - se_ref)) < 1e-10
        end

        vcov_h, se_h = MEM._nongaussian_vcov(p3, m3.U, L3, 3, :student_t; vcov_type=:hessian)
        V_sub_h = vcov_h[sel3, sel3]
        @test maximum(abs.(V_sub_h - Diagonal(diag(V_sub_h)))) > 1e-6
        J_B = MEM.ForwardDiff.jacobian(
            z -> vec(MEM._unpack_lower(view(z, 4:9), 3) * MEM._givens_to_orthogonal(view(z, 1:3), 3)),
            x_sub3)
        se_diag_only = reshape(sqrt.(max.(diag(J_B * Diagonal(diag(V_sub_h)) * J_B'), 0.0)), 3, 3)
        @test maximum(abs.(se_h - se_diag_only)) > 1e-4

        res3 = identify_student_t(m3; n_starts=2, seed=9011)
        VB_res = MEM._vec_B0_vcov(res3, m3)
        @test VB_res !== nothing
        se_res_ref = reshape(sqrt.(max.(diag(VB_res), 0.0)), 3, 3)
        @test maximum(abs.(res3.se - se_res_ref)) < 1e-10

        # MV3-H3: at recursive truth B0 = [1 0; 0.5 1] (θ = 0), se[1, 1] must NOT collapse to 0
        let rng = Xoshiro(9012)
            B_rec = [1.0 0.0; 0.5 1.0]
            ep2 = rand(rng, TDist(5.0), 600, 2) .* sqrt(3.0 / 5.0)
            u2 = ep2 * B_rec'
            Y2 = zeros(600, 2)
            for t in 2:600
                Y2[t, :] = 0.3 .* Y2[t - 1, :] .+ u2[t, :]
            end
            m2 = estimate_var(Y2, 1)
            r_ml = identify_student_t(m2; n_starts=2, seed=9012)
            r_gmm = identify_gmm_moments(m2; moments=:cokurtosis, weighting=:two_step)
            @test r_ml.se[1, 1] > 0.02
            @test r_gmm.se[1, 1] > 0.02
            @test maximum(abs.(reshape(sqrt.(diag(MEM._vec_B0_vcov(r_ml, m2))), 2, 2) - r_ml.se)) < 1e-10
            @test maximum(abs.(reshape(sqrt.(diag(MEM._vec_B0_vcov(r_gmm, m2))), 2, 2) - r_gmm.se)) < 1e-10
        end
    end

    @testset "NGID-01 det(Q) < 0 _vec_B0_vcov, _aligned_overid_wald, and vcov sign alignment" begin
        B_d = [-1.0 0.3 -0.2; 0.2 1.1 0.4; -0.1 0.3 0.9]
        rng = Xoshiro(9008)
        ep_t = rand(rng, TDist(4.0), 300, 3) .* sqrt(2.0 / 4.0)
        u_t = ep_t * B_d'
        Y_t = zeros(300, 3)
        for t in 2:300
            Y_t[t, :] = 0.3 .* Y_t[t - 1, :] .+ u_t[t, :]
        end
        md_t = estimate_var(Y_t, 1)
        rs_t = identify_student_t(md_t; n_starts=2, seed=8)
        if det(rs_t.Q) > 0
            rs_t = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
                label_shocks(rs_t; by=:reference, B_ref=rs_t.B0 * Diagonal([1.0, 1.0, -1.0]))
            end
        end
        @test det(rs_t.Q) < 0

        VB_t = MEM._vec_B0_vcov(rs_t, md_t)
        @test VB_t !== nothing
        Lm_t = Matrix(MEM.safe_cholesky(md_t.Sigma))
        p_Lt = MEM._vech_lower(Lm_t)
        th_t = MEM._Q_givens_angles(rs_t.Q, 3)
        S_last = Diagonal([1.0, 1.0, -1.0])
        sel_t = vcat(1:3, 7:12)
        J_true_t = MEM.ForwardDiff.jacobian(
            z -> vec(MEM._unpack_lower(view(z, 4:9), 3) * MEM._givens_to_orthogonal(view(z, 1:3), 3) * S_last),
            vcat(th_t, p_Lt))
        VB_true_t = J_true_t * rs_t.vcov[sel_t, sel_t] * J_true_t'
        @test maximum(abs.(VB_t - VB_true_t)) < 1e-12

        mask = BitMatrix([false true true; true false true; false false false])
        w_got, perm, signs, B_al, _ = MEM._aligned_overid_wald(rs_t, md_t, rs_t.B0, rs_t.se, mask)
        VB_true_al = MEM._align_vec_B0_vcov(VB_true_t, perm, signs, 3)
        idx = [i + (j - 1) * 3 for j in 1:3 for i in 1:3 if mask[i, j]]
        w_true = MEM._wald_rvr(vec(B_al)[idx], VB_true_al[idx, idx])
        @test isapprox(w_got.statistic, w_true.statistic; rtol=1e-10)
        @test isapprox(w_got.pvalue, w_true.pvalue; atol=1e-12)

        # Asymmetric distributions (:pml and :mixture_normal_asym) with det(Q) < 0
        rng = Xoshiro(9001)
        ep_p = rand(rng, TDist(4.0), 300, 3) .* sqrt(2.0 / 4.0)
        u_p = ep_p * B_d'
        Y_p = zeros(300, 3)
        for t in 2:300
            Y_p[t, :] = 0.3 .* Y_p[t - 1, :] .+ u_p[t, :]
        end
        md_p = estimate_var(Y_p, 1)

        d_mix = MixtureModel([Normal(-1.0, 0.5), Normal(2.0, 1.2)], [0.65, 0.35])
        rng = Xoshiro(9021)
        ep_m = (rand(rng, d_mix, 400, 3) .- mean(d_mix)) ./ std(d_mix)
        u_m = ep_m * B_d'
        Y_m = zeros(400, 3)
        for t in 2:400
            Y_m[t, :] = 0.3 .* Y_m[t - 1, :] .+ u_m[t, :]
        end
        md_m = estimate_var(Y_m, 1)

        for (dist, md_a, rs_asym_raw) in ((:pml, md_p, identify_pml(md_p; n_starts=2, seed=8)),
                                          (:mixture_normal_asym, md_m, identify_mixture_normal(md_m; asymmetric=true, n_starts=2, seed=8)))
            rs_asym = det(rs_asym_raw.Q) < 0 ? rs_asym_raw :
                Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
                    label_shocks(rs_asym_raw; by=:reference, B_ref=rs_asym_raw.B0 * S_last)
                end
            @test det(rs_asym.Q) < 0
            Lm_a = Matrix(MEM.safe_cholesky(md_a.Sigma))
            p_La, Delta1_a = MEM._stage1_cholesky_influence(md_a.U, Lm_a)
            Z_a = Matrix{Float64}(transpose(LowerTriangular(Lm_a) \ transpose(md_a.U)))
            ld_a = -sum(i -> log(abs(Lm_a[i, i])), 1:3)
            VB_a = MEM._vec_B0_vcov(rs_asym, md_a)
            @test VB_a !== nothing
            th_a = MEM._Q_givens_angles(rs_asym.Q, 3)
            dp_al = MEM._ml_dist_init(rs_asym, [1, 2, 3])
            p_al = vcat(th_a, dp_al)
            n2_a = length(p_al)
            sel_a = vcat(1:3, (n2_a + 1):(n2_a + 6))
            J_true_a = MEM.ForwardDiff.jacobian(
                z -> vec(MEM._unpack_lower(view(z, 4:9), 3) * MEM._givens_to_orthogonal(view(z, 1:3), 3) * S_last),
                vcat(th_a, p_La))
            VB_true_a = J_true_a * rs_asym.vcov[sel_a, sel_a] * J_true_a'
            @test maximum(abs.(VB_a - VB_true_a)) < 1e-12

            obs_oracle = (p, z_t, ld_v) -> begin
                Tθ = eltype(p)
                a_p = p[1:3]
                dp_p = p[4:end]
                Q_p = MEM._givens_to_orthogonal(a_p, 3) * S_last
                eps_t = Q_p' * z_t
                ll = Tθ(ld_v)
                for j in 1:3
                    if dist === :pml
                        idx_j = (j - 1) * 2
                        ll += MEM._pearson_iv_logpdf(eps_t[j], dp_p[idx_j + 1], Tθ(2.05) + exp(dp_p[idx_j + 2]))
                    else
                        idx_j = (j - 1) * 3
                        pm, m1, s1, m2, s2 = MEM._unpack_shock_mixture_asym(dp_p[idx_j + 1], dp_p[idx_j + 2], dp_p[idx_j + 3])
                        ll += MEM._mixture_normal_logpdf(eps_t[j], pm, m1, s1, m2, s2)
                    end
                end
                ll
            end
            sum_ll_or = (phi, Zmat, ld_v) -> -sum(t -> obs_oracle(phi, @view(Zmat[t, :]), ld_v), 1:size(Zmat, 1))
            h4_or = eps(Float64)^(1 / 5)
            H22_or = zeros(n2_a, n2_a)
            for j in 1:n2_a
                hj = h4_or * max(0.25, abs(p_al[j]))
                pp1 = copy(p_al); pm1 = copy(p_al); pp2 = copy(p_al); pm2 = copy(p_al)
                pp1[j] += hj; pm1[j] -= hj; pp2[j] += 2hj; pm2[j] -= 2hj
                g1 = MEM.ForwardDiff.gradient(p -> sum_ll_or(p, Z_a, ld_a), pp1)
                g2 = MEM.ForwardDiff.gradient(p -> sum_ll_or(p, Z_a, ld_a), pm1)
                g3 = MEM.ForwardDiff.gradient(p -> sum_ll_or(p, Z_a, ld_a), pp2)
                g4 = MEM.ForwardDiff.gradient(p -> sum_ll_or(p, Z_a, ld_a), pm2)
                H22_or[:, j] .= (-g3 .+ 8 .* g1 .- 8 .* g2 .+ g4) ./ (12 * hj)
            end
            H22_or = 0.5 .* (H22_or .+ transpose(H22_or))
            Ua_t = Matrix{Float64}(transpose(md_a.U))
            rms_La = max(norm(p_La) / sqrt(6.0), 1.0)
            H21_or = zeros(n2_a, 6)
            grad_pl_or = plv -> begin
                Lp_x = MEM._unpack_lower(plv, 3)
                Zp_x = Matrix{Float64}(transpose(LowerTriangular(Lp_x) \ Ua_t))
                ld_x = -sum(i -> log(max(abs(Lp_x[i, i]), 1e-16)), 1:3)
                MEM.ForwardDiff.gradient(p -> sum_ll_or(p, Zp_x, ld_x), p_al)
            end
            for j in 1:6
                aj = abs(p_La[j])
                hj = aj > 0 ? min(h4_or * aj, 0.05 * aj) : h4_or * rms_La
                pp1 = copy(p_La); pm1 = copy(p_La); pp2 = copy(p_La); pm2 = copy(p_La)
                pp1[j] += hj; pm1[j] -= hj; pp2[j] += 2hj; pm2[j] -= 2hj
                H21_or[:, j] .= (-grad_pl_or(pp2) .+ 8 .* grad_pl_or(pp1) .-
                                 8 .* grad_pl_or(pm1) .+ grad_pl_or(pm2)) ./ (12 * hj)
            end
            G_or = reduce(vcat, [MEM.ForwardDiff.gradient(p -> obs_oracle(p, @view(Z_a[t, :]), ld_a), p_al)' for t in 1:size(Z_a, 1)])
            vcov_or = MEM._twostep_ml_joint_vcov(Delta1_a, G_or, H22_or, H21_or, :sandwich)
            k_flip = dist === :pml ? 3 + 5 : 3 + 8
            @test maximum(abs.(rs_asym.vcov[1:3, k_flip])) > 1e-4
            @test maximum(abs.(rs_asym.vcov - vcov_or)) < 1e-10
        end

        # Sibling _vec_B0_vcov methods (GARCHSVARResult & SmoothTransitionSVARResult) with det(Q) < 0
        θ_s = [0.25, -0.15, 0.30]
        Q_pos = MEM._givens_to_orthogonal(θ_s, 3)
        Q_neg = Q_pos * S_last
        B0_neg = Lm_t * Q_neg
        V_ang = [0.02 0.004 -0.003; 0.004 0.03 0.005; -0.003 0.005 0.025]
        V_garch = zeros(12, 12)
        V_garch[1:3, 1:3] = V_ang
        V_garch[4:12, 4:12] = Matrix(0.01I, 9, 9)
        garch_res = GARCHSVARResult{Float64}(B0_neg, Q_neg, ones(3, 3), ones(300, 3), zeros(300, 3),
                                             -100.0, true, 10, fill(0.1, 3, 3), V_garch)
        VB_garch = MEM._vec_B0_vcov(garch_res, md_t)
        @test VB_garch !== nothing
        J_garch_true = MEM.ForwardDiff.jacobian(
            a -> vec(Lm_t * MEM._givens_to_orthogonal(a, 3) * S_last), θ_s)
        @test maximum(abs.(VB_garch - J_garch_true * V_ang * J_garch_true')) < 1e-12

        n_st = 3
        n_L_st = n_st * (n_st + 1) ÷ 2
        n_ang_st = n_st * (n_st - 1) ÷ 2
        s_var = collect(range(-2.0, 2.0, length=300))
        σs = std(s_var)
        pdim_st = n_L_st + n_ang_st + n_st + 2
        V_st = Matrix(0.005I, pdim_st, pdim_st)
        V_st[n_L_st .+ (1:3), n_L_st .+ (1:3)] = V_ang
        V_st[1, n_L_st + 3] = 0.002
        V_st[n_L_st + 3, 1] = 0.002
        st_res = SmoothTransitionSVARResult{Float64}(
            B0_neg, Q_neg, [md_t.Sigma, 2.0 * md_t.Sigma],
            [ones(3), [1.5, 2.0, 3.0]], 1.0 / σs, 0.0, s_var, fill(0.5, 300),
            -100.0, true, 10, fill(0.1, 3, 3), V_st, md_t.U)
        VB_st = MEM._vec_B0_vcov(st_res, md_t)
        @test VB_st !== nothing
        logγ_lo = log(1e-3 / σs)
        logγ_hi = log(20.0 / σs)
        p_st = vcat(MEM._st_pack_L(Lm_t), θ_s, log.([1.5, 2.0, 3.0]),
                    MEM._st_x_from_gamma(1.0 / σs, logγ_lo, logγ_hi), 0.0)
        J_st_true = MEM.ForwardDiff.jacobian(z -> begin
            Lp = MEM._st_unpack_L(view(z, 1:n_L_st), n_st)
            Qp = MEM._givens_to_orthogonal(z[(n_L_st + 1):(n_L_st + n_ang_st)], n_st) * S_last
            vec(Lp * Qp)
        end, p_st)
        @test maximum(abs.(VB_st - J_st_true * V_st * J_st_true')) < 1e-12
    end

end
