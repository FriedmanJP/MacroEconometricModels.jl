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
const _suppress_warnings = MacroEconometricModels._suppress_warnings
if !@isdefined(simulate_two_regime)
    include(joinpath(TEST_ROOT, "multivariate", "svar", "id_dgps.jl"))
end

function _sim_ll_var_mc(rng::AbstractRNG, T_obs::Int, B0::AbstractMatrix{T},
                        A_list::Vector{Matrix{T}};
                        nu::AbstractVector{T}=zeros(T, size(B0, 1)),
                        burnin::Int=200) where {T<:AbstractFloat}
    n = size(B0, 1)
    p = length(A_list)
    tot = T_obs + burnin
    d = TDist(12)
    sc = sqrt(T(12) / T(10))
    E = T.(rand(rng, d, tot, n) ./ sc)
    Y = zeros(T, tot, n)
    for t in (p + 1):tot
        u_t = B0 * @view(E[t, :])
        y_t = nu .+ u_t
        for l in 1:p
            y_t .+= A_list[l] * @view(Y[t - l, :])
        end
        @views Y[t, :] .= y_t
    end
    return Y[(burnin + 1):end, :], E[(burnin + 1):end, :]
end

@testset "Non-Gaussian SVAR Monte Carlo & Full-T Recovery (:slow)" begin

    @testset "NGID-01 AC-2: Misspecified PML sandwich CI coverage (100 reps)" begin
        _suppress_warnings() do
            B_true = [1.0 0.3; -0.4 1.0]
            A_mc = [0.4 * Matrix{Float64}(I, 2, 2)]
            L_pop = cholesky(Symmetric(B_true * B_true')).L
            Q_pop = Matrix(L_pop) \ B_true
            if det(Q_pop) < 0
                Q_pop[:, 2] .*= -1.0
            end
            theta_true = MEM._orthogonal_to_givens(Q_pop, 2)[1]

            n_reps = 100
            cov_th_sand = 0
            cov_th_hess = 0
            cov_B12_sand = 0
            cov_B21_sand = 0
            se_th_sand = Float64[]
            se_th_hess = Float64[]
            n_ok = 0

            for rep in 1:n_reps
                rng = Xoshiro(90200 + rep)
                Y_r, _ = simulate_svar(B_true, A_mc; Tobs=500, shocks=:t, rng=rng)
                m_r = estimate_var(Y_r, 1)
                r_s = identify_mixture_normal(m_r; asymmetric=true, cov_type=:auto,
                                              n_starts=2, seed=90200 + rep)
                perm, signs = MEM._match_columns(B_true, r_s.B0)
                B_al = r_s.B0[:, perm] .* signs'
                se_s_al = r_s.se[:, perm]
                Q_al = r_s.Q[:, perm] .* signs'
                if det(Q_al) < 0
                    Q_al[:, 2] .*= -1.0
                end
                ang_al = MEM._orthogonal_to_givens(Q_al, 2)[1]
                dth = mod(ang_al - theta_true + pi / 2, pi) - pi / 2
                abs(dth) > 0.4 && continue
                n_ok += 1

                se_s = sqrt(max(r_s.vcov[1, 1], 0.0))
                L_r = MEM.safe_cholesky(m_r.Sigma)
                ang_r = MEM._Q_givens_angles(r_s.Q, 2)
                dp_r = MEM._ml_dist_init(r_s, [1, 2])
                if det(r_s.Q) < 0
                    dp_r[5] = -dp_r[5]
                end
                vcov_h, _ = MEM._nongaussian_vcov(
                    vcat(ang_r, dp_r), m_r.U, L_r, 2, :mixture_normal_asym; vcov_type=:hessian)
                se_h = sqrt(max(vcov_h[1, 1], 0.0))

                push!(se_th_sand, se_s)
                push!(se_th_hess, se_h)
                cov_th_sand += Int(abs(dth) <= 1.96 * se_s)
                cov_th_hess += Int(abs(dth) <= 1.96 * se_h)
                cov_B12_sand += Int(abs(B_al[1, 2] - B_true[1, 2]) <= 1.96 * se_s_al[1, 2])
                cov_B21_sand += Int(abs(B_al[2, 1] - B_true[2, 1]) <= 1.96 * se_s_al[2, 1])
            end

            @test n_ok >= round(Int, 0.85 * n_reps)
            @test 0.84 <= cov_th_sand / n_ok <= 0.99
            @test 0.84 <= cov_B12_sand / n_ok <= 0.99
            @test 0.84 <= cov_B21_sand / n_ok <= 0.99
            @test mean(se_th_sand) > mean(se_th_hess)
            @test cov_th_hess / n_ok < cov_th_sand / n_ok
        end
    end

    @testset "SID-10 K-regime Wald size (200 reps) & power (100 reps)" begin
        _suppress_warnings() do
            n_sid = 2
            B_rec = [1.0 0.0; 0.5 1.0]
            A = [0.4 * Matrix{Float64}(I, n_sid, n_sid)]
            n_reps = 200
            Tobs_w = 500
            n_rej_size = 0
            n_ok_size = 0
            for r in 1:n_reps
                Ys, regs = simulate_two_regime(B_rec, A, [1.5, 1.5]; Tobs=Tobs_w,
                                               split=0.5, rng=Xoshiro(73900 + r))
                m_s = estimate_var(Ys, 1)
                try
                    ev_s = identify_external_volatility(m_s, regs[2:end]; regimes=2)
                    wt = test_lambda_distinct(ev_s; pairs=[(1, 2)])
                    n_ok_size += 1
                    n_rej_size += Int(wt.pvalue[1] < 0.05)
                catch
                    continue
                end
            end
            @test n_ok_size >= 100
            size_est = n_rej_size / n_ok_size
            @test 0.0 <= size_est <= 0.20

            n_rej_pow = 0
            n_ok_pow = 0
            for r in 1:100
                Yp, regp = simulate_two_regime(B_rec, A, [1.0, 2.0]; Tobs=Tobs_w,
                                               split=0.5, rng=Xoshiro(73950 + r))
                m_p = estimate_var(Yp, 1)
                try
                    ev_p = identify_external_volatility(m_p, regp[2:end]; regimes=2)
                    wt = test_lambda_distinct(ev_p; pairs=[(1, 2)])
                    n_ok_pow += 1
                    n_rej_pow += Int(wt.pvalue[1] < 0.05)
                catch
                    continue
                end
            end
            @test n_ok_pow >= 50
            @test n_rej_pow / n_ok_pow > 0.80
        end
    end

    @testset "SID-22 Student-t LR overidentification size (200 reps) & power (100 reps)" begin
        _suppress_warnings() do
            n_reps = 200
            Tobs_lr = 500
            B_rec = [1.0 0.0; 0.45 1.0]
            A_lr = [0.4 * Matrix{Float64}(I, 2, 2)]
            mask_true = [NaN 0.0; NaN NaN]
            mask_false = [NaN NaN; 0.0 NaN]
            n_rej_size = 0
            n_ok_size = 0
            n_rej_pow = 0
            n_ok_pow = 0
            for r in 1:n_reps
                Ys, _ = simulate_svar(B_rec, A_lr; Tobs=Tobs_lr, shocks=:t, rng=Xoshiro(75100 + r))
                m_s = estimate_var(Ys, 1)
                try
                    ml_s = identify_student_t(m_s)
                    ot = test_overidentification(m_s, ml_s; restrictions=mask_true)
                    n_ok_size += 1
                    n_rej_size += Int(ot.pvalue < 0.05)
                catch
                    continue
                end
            end
            @test n_ok_size >= 100
            size_est = n_rej_size / n_ok_size
            @test 0.01 <= size_est <= 0.12

            for r in 1:100
                Yp, _ = simulate_svar(B_rec, A_lr; Tobs=Tobs_lr, shocks=:t, rng=Xoshiro(75300 + r))
                m_p = estimate_var(Yp, 1)
                try
                    ml_p = identify_student_t(m_p)
                    op = test_overidentification(m_p, ml_p; restrictions=mask_false)
                    n_ok_pow += 1
                    n_rej_pow += Int(op.pvalue < 0.05)
                catch
                    continue
                end
            end
            @test n_ok_pow >= 50
            @test n_rej_pow / n_ok_pow > 0.80
        end
    end

    @testset "Lanne-Luoto (2021) Table 1 Monte Carlo (200 reps)" begin
        theta_rot = -pi / 5
        c_rot, s_rot = cos(theta_rot), sin(theta_rot)
        B_true = [c_rot -s_rot; s_rot c_rot]
        A_true = [[0.50 0.10; -0.05 0.45]]
        R_true = zeros(1, 4)
        R_true[1, 1] = 1.0
        r_true = [cos(theta_rot)]

        n_mc = 200
        rng = Random.Xoshiro(12345)
        b_errs = zeros(n_mc)
        b11_biases = zeros(n_mc)
        j_rejects = 0
        lr_rejects = 0
        wald_rejects = 0

        for m in 1:n_mc
            Ym, _ = _sim_ll_var_mc(rng, 500, B_true, A_true)
            est = estimate_lanne_luoto_gmm(Ym, 1;
                                           weighting=:two_step,
                                           moment_selection=:none,
                                           n_starts=3,
                                           rng=Random.Xoshiro(10_000 + m))
            best_b = copy(est.B0)
            best_d = Inf
            for p_idx in MEM._permutations(2)
                for sgn in Iterators.product((-1.0, 1.0), (-1.0, 1.0))
                    cand = hcat(sgn[1] * est.B0[:, p_idx[1]], sgn[2] * est.B0[:, p_idx[2]])
                    d = norm(cand - B_true)
                    if d < best_d
                        best_d = d
                        best_b = cand
                    end
                end
            end
            b_errs[m] = best_d
            b11_biases[m] = best_b[1, 1] - B_true[1, 1]
            est.J_pvalue < 0.05 && (j_rejects += 1)
            t_lr = test_svar_hypothesis(est, R_true, r_true; method=:gmm_lr)
            t_lr.pvalue < 0.05 && (lr_rejects += 1)
            t_w = test_svar_hypothesis(est, R_true, r_true; method=:wald)
            t_w.pvalue < 0.05 && (wald_rejects += 1)
        end

        @test abs(mean(b11_biases)) < 0.05
        @test abs(median(b11_biases)) < 0.03
        @test j_rejects / n_mc <= 0.15
        @test lr_rejects / n_mc <= 0.15
        @test lr_rejects < wald_rejects
    end

    @testset "Lewis TVV-ID Full-T SV Recovery (Tobs=20000/40000)" begin
        @testset "recovers B on SV fixture (n=2)" begin
            qs = Float64[]
            for s in (102, 202, 302)
                Y, _, Q0t, _ = generate_sv_var(; n=2, Tobs=20000, rng=Xoshiro(s),
                    rhos=[0.97, 0.85], sigmas=[0.25, 0.20])
                m = MEM.estimate_var(Y, 1)
                r = MEM.identify_lewis_tvv(m; rng=Xoshiro(s + 1))
                push!(qs, MEM.q_distance(r.Q, Q0t))
                @test r.weak_id == false
            end
            @test maximum(qs) < 0.4
            @test sum(qs) / length(qs) < 0.25
            Y, _, _, _ = generate_sv_var(; n=2, Tobs=20000, rng=Xoshiro(102),
                rhos=[0.97, 0.85], sigmas=[0.25, 0.20])
            r = MEM.identify_lewis_tvv(MEM.estimate_var(Y, 1); rng=Xoshiro(103))
            @test r.converged == true
            @test occursin("Lewis", sprint(show, r))
        end

        @testset "recovers B on SV fixture (n=3)" begin
            qs = Float64[]
            for s in (104, 204, 304)
                Y, _, Q0t, _ = generate_sv_var(; n=3, Tobs=40000, rng=Xoshiro(s),
                    rhos=[0.98, 0.96, 0.94], sigmas=[0.22, 0.32, 0.38])
                m = MEM.estimate_var(Y, 1)
                r = MEM.identify_lewis_tvv(m; rng=Xoshiro(s + 1))
                push!(qs, MEM.q_distance(r.Q, Q0t))
                @test r.weak_id == false
            end
            @test maximum(qs) < 0.25
            @test sum(qs) / length(qs) < 0.2
        end
    end

    @testset "BB SV-SVAR Full-T MCEM Recovery (Tobs=2000/3000)" begin
        @testset "recovers B (n=2)" begin
            for s in (2, 12, 22)
                Y, B0t, _, _ = generate_sv_var(; n=2, Tobs=2000, rng=Xoshiro(s))
                r = MEM.estimate_sv_svar(Y, 1; rng=Xoshiro(s + 1))
                @test r.converged == true
                @test MEM._procrustes_distance(r.B, B0t) < 0.2
                @test all(x -> -1 < x < 1, r.rhos)
                @test all(x -> x > 0, r.sigmas)
                @test size(r.H_smooth) == (1999, 2)
                @test all(isfinite, r.H_smooth)
            end
            Y, _, _, _ = generate_sv_var(; n=2, Tobs=2000, rng=Xoshiro(2))
            r = MEM.estimate_sv_svar(Y, 1; rng=Xoshiro(3))
            @test occursin("SV-SVAR", sprint(show, r))
            @test length(r.loglik) == r.iters
            @test all(isfinite, r.loglik)
            tail = r.loglik[max(1, end - 9):end]
            @test maximum(tail) - minimum(tail) < 0.5 * abs(tail[end])
        end

        @testset "recovers B (n=3)" begin
            for s in (4, 14)
                Y, B0t, _, _ = generate_sv_var(; n=3, Tobs=3000, rng=Xoshiro(s))
                runs = [MEM.estimate_sv_svar(Y, 1; rng=Xoshiro(e))
                        for e in (s + 1, s + 101, s + 201, s + 301, s + 401)]
                @test count(r -> r.converged, runs) >= 3
                conv = filter(r -> r.converged, runs)
                r = argmax(r -> r.loglik[end], conv)
                @test MEM._procrustes_distance(r.B, B0t) < 0.2
            end
        end

        @testset "partial hetero flags homoskedastic shock" begin
            Yp, Bpt, _, _ = generate_sv_var(; n=2, Tobs=2000, rng=Xoshiro(30),
                sigmas=[0.25, 0.0])
            rp = MEM.estimate_sv_svar(Yp, 1; hetero=[true, false], rng=Xoshiro(31))
            @test rp.converged == true
            @test rp.hetero == BitVector([true, false])
            b1 = rp.B[:, 1] / norm(rp.B[:, 1])
            t1 = Bpt[:, 1] / norm(Bpt[:, 1])
            @test abs(dot(b1, t1)) > 0.99
            @test isnan(rp.sigmas[2]) && isnan(rp.rhos[2]) && isnan(rp.mus[2])
            @test all(isnan, rp.H_smooth[:, 2])
            @test all(isfinite, rp.H_smooth[:, 1])
        end
    end

end
