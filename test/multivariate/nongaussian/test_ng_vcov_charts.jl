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

@testset "NGID-01 label_shocks vcov Chart Transform & Sibling Types" begin

    # 1. _orthogonal_to_givens ForwardDiff.Dual compatibility (n = 2, 3, 4) & edge cases
    for nn in (2, 3, 4)
        na = nn * (nn - 1) ÷ 2
        θ0 = [0.15 + 0.1 * k for k in 1:na]
        perm_n = nn == 2 ? [2, 1] : (nn == 3 ? [3, 1, 2] : [3, 1, 4, 2])
        signs_n = nn == 2 ? [-1, 1] : (nn == 3 ? [-1, 1, -1] : [-1, 1, 1, -1])
        Q0 = MEM._givens_to_orthogonal(θ0, nn)
        Qn = MEM._col_signed(Q0, perm_n, signs_n)
        M_n = MEM._givens_chart_M(Q0, Qn, perm_n, signs_n, nn)
        θn = MEM._Q_givens_angles(Qn, nn)
        J_ad = MEM.ForwardDiff.jacobian(
            θ -> MEM._orthogonal_to_givens(MEM._givens_to_orthogonal(θ, nn) * M_n, nn), θ0)
        J_new = MEM.ForwardDiff.jacobian(θ -> vec(MEM._givens_to_orthogonal(θ, nn)), θn)
        J_old = MEM.ForwardDiff.jacobian(θ -> vec(MEM._givens_to_orthogonal(θ, nn) * M_n), θ0)
        @test all(isfinite, J_ad)
        @test maximum(abs.(J_new * J_ad - J_old)) < 1e-12
    end
    J_pi = MEM._givens_chart_jacobian([0.0], [-1.0 0.0; 0.0 -1.0], [Float64(π)], 2)
    @test isapprox(J_pi, ones(1, 1); atol=1e-12)
    P_gl = [0.0 1.0 0.0; 0.0 0.0 1.0; 1.0 0.0 0.0]
    J_gl = MEM._givens_chart_jacobian(zeros(3), P_gl, MEM._Q_givens_angles(P_gl, 3), 3)
    @test size(J_gl) == (3, 3) && all(isfinite, J_gl)

    # Independent oracle two-step Murphy-Topel covariance at (result.Q, result.dist_params, vech(L))
    function _oracle_ml_vcov(res::NonGaussianMLResult, mod::VARModel)
        nn = nvars(mod)
        Lm = Matrix(MEM.safe_cholesky(mod.Sigma))
        p_L, Delta1 = MEM._stage1_cholesky_influence(mod.U, Lm)
        Zm = Matrix{Float64}(transpose(LowerTriangular(Lm) \ transpose(mod.U)))
        ld = -sum(i -> log(abs(Lm[i, i])), 1:nn)
        θv = MEM._Q_givens_angles(res.Q, nn)
        dpv = MEM._ml_dist_init(res, collect(1:nn))
        pv0 = vcat(θv, dpv)
        n2 = length(pv0)
        nL = length(p_L)
        Sl = det(res.Q) < 0 ? Diagonal([j < nn ? 1.0 : -1.0 for j in 1:nn]) : I
        d_sym = res.distribution
        obs_ll = (pv, z_t, ld_v) -> begin
            Tθ = eltype(pv)
            Qp = MEM._givens_to_orthogonal(pv[1:3], 3) * Sl
            eps_t = Qp' * z_t
            ll = Tθ(ld_v)
            dpp = pv[4:end]
            for j in 1:3
                if d_sym === :student_t
                    ll += MEM._student_t_logpdf(eps_t[j], Tθ(2.01) + exp(dpp[j]))
                elseif d_sym === :pml
                    idx = (j - 1) * 2
                    ll += MEM._pearson_iv_logpdf(eps_t[j], dpp[idx + 1], Tθ(2.05) + exp(dpp[idx + 2]))
                elseif d_sym === :mixture_normal_asym
                    idx = (j - 1) * 3
                    pm, m1, s1, m2, s2 = MEM._unpack_shock_mixture_asym(
                        dpp[idx + 1], dpp[idx + 2], dpp[idx + 3])
                    ll += MEM._mixture_normal_logpdf(eps_t[j], pm, m1, s1, m2, s2)
                elseif d_sym === :skew_normal
                    ll += MEM._skew_normal_std_logpdf(eps_t[j], dpp[j])
                end
            end
            ll
        end
        vt = res.dist_params[:vcov_type]
        # Independent oracle H_22 & H_21 via 4-point Richardson FD of exact 1-level ForwardDiff.gradient
        sum_ll_Z = (phi, Zmat, ld_v) -> -sum(t -> obs_ll(phi, @view(Zmat[t, :]), ld_v), 1:size(Zmat, 1))
        h4 = eps(Float64)^(1 / 5)
        H22_or = zeros(n2, n2)
        for j in 1:n2
            hj = h4 * max(0.25, abs(pv0[j]))
            pp1 = copy(pv0); pm1 = copy(pv0); pp2 = copy(pv0); pm2 = copy(pv0)
            pp1[j] += hj; pm1[j] -= hj; pp2[j] += 2hj; pm2[j] -= 2hj
            g1 = MEM.ForwardDiff.gradient(p -> sum_ll_Z(p, Zm, ld), pp1)
            g2 = MEM.ForwardDiff.gradient(p -> sum_ll_Z(p, Zm, ld), pm1)
            g3 = MEM.ForwardDiff.gradient(p -> sum_ll_Z(p, Zm, ld), pp2)
            g4 = MEM.ForwardDiff.gradient(p -> sum_ll_Z(p, Zm, ld), pm2)
            H22_or[:, j] .= (-g3 .+ 8 .* g1 .- 8 .* g2 .+ g4) ./ (12 * hj)
        end
        H22_or = 0.5 .* (H22_or .+ transpose(H22_or))
        U_t = Matrix{Float64}(transpose(mod.U))
        rms_L = max(norm(p_L) / sqrt(nL), 1.0)
        H21_or = zeros(n2, nL)
        grad_at_pl = plv -> begin
            Lp_x = MEM._unpack_lower(plv, nn)
            Zp_x = Matrix{Float64}(transpose(LowerTriangular(Lp_x) \ U_t))
            ld_x = -sum(i -> log(max(abs(Lp_x[i, i]), 1e-16)), 1:nn)
            MEM.ForwardDiff.gradient(p -> sum_ll_Z(p, Zp_x, ld_x), pv0)
        end
        for j in 1:nL
            aj = abs(p_L[j])
            hj = aj > 0 ? min(h4 * aj, 0.05 * aj) : h4 * rms_L
            pp1 = copy(p_L); pm1 = copy(p_L); pp2 = copy(p_L); pm2 = copy(p_L)
            pp1[j] += hj; pm1[j] -= hj; pp2[j] += 2hj; pm2[j] -= 2hj
            H21_or[:, j] .= (-grad_at_pl(pp2) .+ 8 .* grad_at_pl(pp1) .-
                             8 .* grad_at_pl(pm1) .+ grad_at_pl(pm2)) ./ (12 * hj)
        end
        G = reduce(vcat, [MEM.ForwardDiff.gradient(pv -> obs_ll(pv, @view(Zm[t, :]), ld), pv0)' for t in 1:size(Zm, 1)])
        MEM._twostep_ml_joint_vcov(Delta1, G, H22_or, H21_or, vt)
    end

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

    sn_raw = SkewNormal(0.0, 1.0, 3.0)
    ep_sn3 = (rand(Xoshiro(9055), sn_raw, 500, 3) .- mean(sn_raw)) ./ std(sn_raw)
    u_sn3 = ep_sn3 * B3'
    Y_sn3 = zeros(500, 3)
    for t in 2:500; Y_sn3[t, :] = 0.3 .* Y_sn3[t - 1, :] .+ u_sn3[t, :]; end
    m_sn3 = estimate_var(Y_sn3, 1)

    mask_orig = BitMatrix([false true true; false false true; false false false])
    perm_ref = [3, 1, 2]
    signs_ref = [-1, 1, -1]
    perm_flip = [2, 1, 3]

    r_cases = (
        (:student_t, m_t3, identify_student_t(m_t3; n_starts=2, tol=1e-11, seed=8), 1e-10),
        (:pml, m_t3, identify_pml(m_t3; n_starts=2, tol=1e-11, seed=8), 1e-10),
        (:mixture_normal_asym, m_m3, identify_mixture_normal(m_m3; asymmetric=true, cov_type=:opg, n_starts=2, seed=8), 1e-10),
        (:mixture_normal_asym, m_m3, identify_mixture_normal(m_m3; asymmetric=true, n_starts=2, tol=1e-11, max_iter=1000, seed=8), 1e-8),
        (:skew_normal, m_sn3, identify_skew_normal(m_sn3; n_starts=2, tol=1e-11, seed=8), 1e-10),
    )
    for (d_name, m_d, r_d, or_tol) in r_cases
        r_ref = label_shocks(r_d; by=:reference, B_ref=r_d.B0[:, perm_ref] .* signs_ref')
        @test det(r_ref.Q) * det(r_d.Q) > 0
        S_rest = Int.(sign.(r_d.B0[:, perm_flip]))
        r_rest = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
            label_shocks(r_d; by=:restrictions, restrictions=S_rest)
        end
        p_rest = [argmax([abs(dot(r_rest.Q[:, j], r_d.Q[:, k])) for k in 1:3]) for j in 1:3]
        @test sort(p_rest) == [1, 2, 3]
        r_flip = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
            label_shocks(r_d; by=:reference, B_ref=r_d.B0[:, perm_flip])
        end
        @test det(r_flip.Q) * det(r_d.Q) < 0

        ov_orig = test_overidentification(m_d, r_d; restrictions=mask_orig)
        @test haskey(ov_orig.details, :wald_statistic)

        for (r_lab, p_lab) in ((r_ref, perm_ref), (r_rest, p_rest), (r_flip, perm_flip))
            VB_lab = MEM._vec_B0_vcov(r_lab, m_d)
            @test VB_lab !== nothing
            @test maximum(abs.(reshape(sqrt.(diag(VB_lab)), 3, 3) - r_lab.se)) < 1e-10

            V_or = _oracle_ml_vcov(r_lab, m_d)
            @test maximum(abs.(r_lab.vcov - V_or)) < or_tol

            if haskey(r_lab.dist_params, :alpha)
                @test r_lab.dist_params[:all_params] == r_lab.dist_params[:alpha]
            elseif haskey(r_lab.dist_params, :kappa)
                @test r_lab.dist_params[:all_params] ==
                      vcat(r_lab.dist_params[:kappa], r_lab.dist_params[:nu])
            elseif haskey(r_lab.dist_params, :mu1)
                @test r_lab.dist_params[:all_params] ==
                      vcat(r_lab.dist_params[:p_mix], r_lab.dist_params[:mu1], r_lab.dist_params[:sigma1])
            end

            mask_perm = mask_orig[:, p_lab]
            ov_perm = test_overidentification(m_d, r_lab; restrictions=mask_perm)
            @test isapprox(ov_perm.statistic, ov_orig.statistic; atol=1e-8)
            @test isapprox(ov_perm.details[:wald_statistic], ov_orig.details[:wald_statistic]; atol=1e-8)

            ov_same = test_overidentification(m_d, r_lab; restrictions=mask_orig)
            @test isapprox(ov_same.statistic, ov_orig.statistic; atol=1e-8)
            @test isapprox(ov_same.details[:wald_statistic], ov_orig.details[:wald_statistic]; atol=1e-8)
        end
    end

    # Empty / dummy vcov guards (must not throw)
    r_empty = NonGaussianMLResult{Float64}(
        B3, Matrix{Float64}(I, 3, 3), zeros(10, 3), :student_t, -1.0, -2.0,
        Dict{Symbol,Any}(:nu => [4.0, 5.0, 6.0], :all_params => [4.0, 5.0, 6.0]),
        zeros(0, 0), zeros(3, 3), true, 1, 1.0, 2.0)
    @test isempty(label_shocks(r_empty; by=:reference, B_ref=B3[:, perm_ref]).vcov)

    # Sibling result types under label_shocks (det preserved & det flipped)
    Lm_s = Matrix(MEM.safe_cholesky(m_t3.Sigma))
    θ_sib = [0.25, -0.15, 0.30]
    Q_sib = MEM._givens_to_orthogonal(θ_sib, 3)
    B0_sib = Lm_s * Q_sib
    V_ang_sib = [0.02 0.004 -0.003; 0.004 0.03 0.005; -0.003 0.005 0.025]
    se_sib, _ = MEM._delta_B0_se(θ_sib, V_ang_sib, a -> Lm_s * MEM._givens_to_orthogonal(a, 3), 3)

    V_garch_s = Matrix(0.01I, 12, 12)
    V_garch_s[1:3, 1:3] = V_ang_sib
    V_garch_s[1, 5] = 0.002; V_garch_s[5, 1] = 0.002
    garch_s = GARCHSVARResult{Float64}(
        B0_sib, Q_sib, ones(3, 3), ones(450, 3) .+ 0.2, zeros(450, 3),
        -100.0, true, 10, se_sib, V_garch_s)
    for (B_ref_s, pm_s) in ((B0_sib[:, perm_ref] .* signs_ref', perm_ref), (B0_sib[:, perm_flip], perm_flip))
        g_l = label_shocks(garch_s; by=:reference, B_ref=B_ref_s)
        VB_g = MEM._vec_B0_vcov(g_l, m_t3)
        @test VB_g !== nothing
        @test maximum(abs.(reshape(sqrt.(diag(VB_g)), 3, 3) - g_l.se)) < 1e-12
        w_g1 = MEM._aligned_overid_wald(garch_s, m_t3, garch_s.B0, garch_s.se, mask_orig)[1]
        w_g2 = MEM._aligned_overid_wald(g_l, m_t3, g_l.B0, g_l.se, mask_orig[:, pm_s])[1]
        @test isapprox(w_g1.statistic, w_g2.statistic; atol=1e-10)
    end

    gmm_s = NonGaussianGMMResult{Float64}(
        B0_sib, Q_sib, θ_sib, V_ang_sib, se_sib, 1.0, 0.5, :both, :two_step,
        zeros(450, 3), m_t3.varnames, ["Shock $j" for j in 1:3])
    gmm_pres = label_shocks(gmm_s; by=:reference, B_ref=B0_sib[:, perm_ref] .* signs_ref')
    gmm_flip = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
        label_shocks(gmm_s; by=:reference, B_ref=B0_sib[:, perm_flip])
    end
    @test maximum(abs.(reshape(sqrt.(diag(MEM._vec_B0_vcov(gmm_pres, m_t3))), 3, 3) - gmm_pres.se)) < 1e-12
    @test maximum(abs.(reshape(sqrt.(diag(MEM._vec_B0_vcov(gmm_flip, m_t3))), 3, 3) - gmm_flip.se)) < 1e-12

    n_L_s = 6; n_ang_s = 3; pdim_s = n_L_s + n_ang_s + 3 + 2
    s_v = collect(range(-2.0, 2.0, length=450))
    σ_s = std(s_v)
    V_st_s = Matrix(0.005I, pdim_s, pdim_s)
    V_st_s[(n_L_s + 1):(n_L_s + 3), (n_L_s + 1):(n_L_s + 3)] = V_ang_sib
    V_st_s[1, n_L_s + 2] = 0.001; V_st_s[n_L_s + 2, 1] = 0.001
    V_st_s[n_L_s + 2, n_L_s + 4] = -0.0015; V_st_s[n_L_s + 4, n_L_s + 2] = -0.0015
    logγ_lo_s = log(1e-3 / σ_s); logγ_hi_s = log(20.0 / σ_s)
    p_st_s = vcat(MEM._st_pack_L(Lm_s), θ_sib, log.([1.5, 2.5, 3.5]),
                  MEM._st_x_from_gamma(1.0 / σ_s, logγ_lo_s, logγ_hi_s), 0.0)
    se_st_s, _ = MEM._delta_B0_se(
        p_st_s, V_st_s,
        z -> MEM._st_unpack_L(view(z, 1:n_L_s), 3) * MEM._givens_to_orthogonal(z[(n_L_s + 1):(n_L_s + 3)], 3), 3)
    st_s = SmoothTransitionSVARResult{Float64}(
        B0_sib, Q_sib, [m_t3.Sigma, 2.0 * m_t3.Sigma], [ones(3), [1.5, 2.5, 3.5]],
        1.0 / σ_s, 0.0, s_v, fill(0.5, 450), -100.0, true, 10, se_st_s, V_st_s, m_t3.U)
    st_flip = label_shocks(st_s; by=:reference, B_ref=B0_sib[:, perm_flip])
    @test maximum(abs.(reshape(sqrt.(diag(MEM._vec_B0_vcov(st_flip, m_t3))), 3, 3) - st_flip.se)) < 1e-12
    @test isapprox(test_lambda_distinct(st_s).statistic[[1, 3, 2]],
                   test_lambda_distinct(st_flip).statistic; atol=1e-12)

    V_ms_s = Matrix(0.01I, 12, 12)
    V_ms_s[1, 10] = 0.002; V_ms_s[10, 1] = 0.002
    se_ms_s = reshape(sqrt.(diag(V_ms_s[1:9, 1:9])), 3, 3)
    ms_s = MarkovSwitchingSVARResult{Float64}(
        B0_sib, Q_sib, [m_t3.Sigma, 2.0 * m_t3.Sigma], [ones(3), [1.5, 2.5, 3.5]],
        fill(0.5, 450, 2), [0.9 0.1; 0.1 0.9], -100.0, true, 10, 2, se_ms_s, V_ms_s, 0.9, zeros(450, 3))
    ms_l = label_shocks(ms_s; by=:reference, B_ref=B0_sib[:, perm_ref] .* signs_ref')
    @test maximum(abs.(reshape(sqrt.(diag(MEM._vec_B0_vcov(ms_l, m_t3))), 3, 3) - ms_l.se)) < 1e-12
    w_ms1 = MEM._aligned_overid_wald(ms_s, m_t3, ms_s.B0, ms_s.se, mask_orig)[1]
    w_ms2 = MEM._aligned_overid_wald(ms_l, m_t3, ms_l.B0, ms_l.se, mask_orig[:, perm_ref])[1]
    @test isapprox(w_ms1.statistic, w_ms2.statistic; atol=1e-12)

end
