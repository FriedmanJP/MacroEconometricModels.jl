# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Slow-tier SVAR Monte Carlo & large-sample recovery tests (AB size, proxy MBB coverage,
# Lewis TVV Tobs=20000, and MCEM SV-SVAR Tobs=2000).

using Test
using MacroEconometricModels
using LinearAlgebra
using Random
using Statistics

if !@isdefined(simulate_svar)
    include(joinpath(TEST_ROOT, "multivariate", "svar", "id_dgps.jl"))
end

_slow_pd(Bhat, Btrue) = MacroEconometricModels._procrustes_distance(
    Matrix{Float64}(Bhat), Matrix{Float64}(Btrue))

function _slow_irf_shock_cor(m, Q, B0t, A, H)
    IRh = MacroEconometricModels.compute_irf(m, Matrix{Float64}(Q), H)
    n = size(B0t, 1)
    Phi = [Matrix{Float64}(I, n, n)]
    for h in 1:H
        push!(Phi, A[1] * Phi[h])
    end
    IRt = permutedims(cat([Phi[h + 1] * B0t for h in 1:H]...; dims=3), (3, 1, 2))
    _, perm, sgn = MacroEconometricModels.align_Q(
        Matrix{Float64}(Q), Matrix{Float64}(_population_Q(B0t)))
    IRta = IRt[:, perm, :] .* reshape(sgn, 1, n, 1)
    [cor(vec(IRh[:, :, j]), vec(IRta[:, :, j])) for j in 1:n]
end

@testset "SVAR Slow Monte Carlo & Large-Sample Recovery" begin

    @testset "overidentified A-model LR size MC" begin
        n = 3
        A_true = [1.0 0.0 0.0; 0.35 1.0 0.0; 0.0 0.25 1.0]
        B_true = Diagonal([1.0, 0.8, 1.2])
        B0 = A_true \ Matrix(B_true)
        A_pat = [1.0 0.0 0.0; NaN 1.0 0.0; 0.0 NaN 1.0]
        B_pat = fill(0.0, n, n)
        for i in 1:n
            B_pat[i, i] = NaN
        end
        pat = SVARPattern(A_pat, B_pat)
        pvals = Float64[]
        for s in 1:12
            rng = Xoshiro(74300 + s)
            Y, _ = simulate_svar(Matrix(B0), [0.3 * Matrix{Float64}(I, n, n)];
                                 Tobs=600, rng=rng)
            model = estimate_var(Y, 1)
            svar = estimate_svar(model, pat; rng=Xoshiro(74350 + s), n_starts=3)
            push!(pvals, svar.lr_pvalue)
        end
        rej = mean(pvals .< 0.05)
        @test 0.0 <= rej <= 0.35
        @test mean(pvals) > 0.2
    end

    @testset "proxy MBB 90% coverage MC at T=400 (200 reps)" begin
        B_true = [1.0 0.3 0.2; 0.5 1.0 0.1; 0.4 0.2 1.0]
        A = [0.5 * Matrix{Float64}(I, 3, 3)]
        true_imp = B_true[2, 1]
        nrep = 200
        ncover = 0
        for r in 1:nrep
            rng = Xoshiro(7500 + r)
            Y, _, z = simulate_proxy_svar(B_true, A; Tobs=400, ρ=0.7, rng=rng)
            m = estimate_var(Y, 1)
            ir = irf(m, 1; method=:proxy, instruments=reshape(z, :, 1),
                     normalize=:unit_variance, ci_method=:bootstrap, bootstrap=:block,
                     n_boot=99, conf_level=0.9, seed=7500 + r)
            lo, hi = ir.ci_lower[1, 2, 1], ir.ci_upper[1, 2, 1]
            s = sign(ir.values[1, 1, 1])
            target = s * true_imp
            ncover += Int(lo <= target <= hi)
        end
        @test ncover / nrep >= 0.80
    end

    @testset "identify_lewis_tvv large-sample recovery" begin
        B_rec = [1.0 0.0; 0.4 1.0]
        A2 = [0.5 * Matrix{Float64}(I, 2, 2)]

        @testset "SV DGP recovers Q, B0, IRFs (Tobs=20000)" begin
            Y, B0t, Q0t, A = generate_sv_var(; n=2, Tobs=20000, rng=Xoshiro(102),
                rhos=[0.97, 0.85], sigmas=[0.25, 0.20])
            m = estimate_var(Y, 1)
            r = identify_lewis_tvv(m; rng=Xoshiro(103))
            @test r.weak_id == false
            @test MacroEconometricModels.q_distance(r.Q, Q0t) < 0.3
            @test _slow_pd(r.B0, B0t) < 0.3
            @test r.J_pvalue > 0.05
            cors = _slow_irf_shock_cor(m, r.Q, B0t, A, 12)
            @test all(>(0.95), cors)
        end

        @testset "homoskedastic control fails loud (weak flag)" begin
            Yh, _ = simulate_svar(B_rec, A2; Tobs=2000, rng=Xoshiro(110))
            rh = identify_lewis_tvv(estimate_var(Yh, 1); n_starts=3, rng=Xoshiro(111))
            @test rh.weak_id == true
            @test occursin("weak identification", rh.message)
        end

        @testset "proportional-shift control fails loud (weak flag)" begin
            # Under proportional volatility Σ_t = c_t Σ, E[e_it e_jt | F_{t-1}] ≡ 0 for every Q:
            # the model is unidentified (not misspecified), so _tvv_strength flags weak_id = true
            # while Hansen's J does not falsely reject.
            Yp, _ = simulate_two_regime(B_rec, A2, [2.0, 2.0]; Tobs=2000,
                                        rng=Xoshiro(120))
            rp = identify_lewis_tvv(estimate_var(Yp, 1); n_starts=5, rng=Xoshiro(121))
            @test rp.weak_id == true
            @test occursin("weak identification", rp.message)
            @test rp.J_pvalue > 0.05
        end
    end

    @testset "identify_sv_svar MCEM recovery" begin
        B_rec = [1.0 0.0; 0.4 1.0]
        A2 = [0.5 * Matrix{Float64}(I, 2, 2)]

        @testset "SV DGP recovers B, Q, IRFs (Tobs=2000)" begin
            Y, B0t, Q0t, A = generate_sv_var(; n=2, Tobs=2000, rng=Xoshiro(71))
            m = estimate_var(Y, 1)
            r = estimate_sv_svar(Y, 1; rng=Xoshiro(171))
            @test r.converged == true
            @test _slow_pd(r.B, B0t) < 0.2
            L = Matrix{Float64}(MacroEconometricModels.safe_cholesky(m.Sigma))
            Q = Matrix{Float64}(L \ r.B)
            @test MacroEconometricModels.q_distance(Q, Q0t) < 0.2
            @test all(isfinite, r.loglik)
            @test length(r.loglik) == r.iters
            cors = _slow_irf_shock_cor(m, Q, B0t, A, 12)
            @test all(>(0.95), cors)
        end

        @testset "misspecified GARCH DGP stays finite" begin
            Yg, _ = simulate_garch_svar(B_rec, A2; Tobs=1500, rng=Xoshiro(172))
            rg = estimate_sv_svar(Yg, 1; max_iter=50, rng=Xoshiro(173))
            @test all(isfinite, rg.B)
            @test abs(mean(rg.H_smooth)) < 0.5
            @test std(vec(rg.H_smooth)) > 0.1
        end
    end

    @testset "#1169 residual bootstrap small-T impact coverage MC (T=60, k=7)" begin
        n_v, p_v, T_v, R_mc = 3, 2, 60, 200
        mu_v = [0.5, -0.3, 0.2]
        A1_v = [0.40 0.10 0.00; 0.00 0.35 0.10; 0.05 0.00 0.30]
        A2_v = [0.10 0.00 0.00; 0.00 0.10 0.00; 0.00 0.00 0.05]
        B0_v = [1.0 0.0 0.0; 0.4 0.9 0.0; -0.2 0.3 0.8]
        schemes = ((:iid, :rademacher), (:wild, :rademacher), (:wild, :mammen), (:block, :rademacher))
        # (a) T=60, k=7: point-estimate containment and dof_adjust=true vs false true-B0 improvement
        for (scheme, wdist) in schemes
            pt_on = zeros(Int, n_v)
            pt_off = zeros(Int, n_v)
            med_on_sum = zeros(n_v)
            med_off_sum = zeros(n_v)
            true90_on = zeros(Int, n_v)
            true90_off = zeros(Int, n_v)
            off90_on = 0
            for rep in 1:R_mc
                rng = Xoshiro(116900 + rep)
                Y_s = zeros(T_v + 20, n_v)
                for t in 3:(T_v + 20)
                    e_t = B0_v * randn(rng, n_v)
                    Y_s[t, :] = mu_v .+ A1_v * Y_s[t - 1, :] .+ A2_v * Y_s[t - 2, :] .+ e_t
                end
                m_s = estimate_var(Y_s[21:end, :], p_v)
                ir_on = irf(m_s, 1; method=:cholesky, ci_method=:bootstrap,
                            bootstrap=scheme, wild_dist=wdist, n_boot=250,
                            conf_level=0.68, dof_adjust=true, seed=116900 + rep)
                ir_off = irf(m_s, 1; method=:cholesky, ci_method=:bootstrap,
                             bootstrap=scheme, wild_dist=wdist, n_boot=250,
                             conf_level=0.68, dof_adjust=false, seed=116900 + rep)
                for i in 1:n_v
                    pt_on[i] += Int(ir_on.ci_lower[1, i, i] <= ir_on.values[1, i, i] <= ir_on.ci_upper[1, i, i])
                    pt_off[i] += Int(ir_off.ci_lower[1, i, i] <= ir_off.values[1, i, i] <= ir_off.ci_upper[1, i, i])
                    d_on = @view ir_on._draws[:, 1, i, i]
                    d_off = @view ir_off._draws[:, 1, i, i]
                    med_on_sum[i] += median(d_on) / ir_on.values[1, i, i]
                    med_off_sum[i] += median(d_off) / ir_off.values[1, i, i]
                    true90_on[i] += Int(quantile(d_on, 0.05) <= B0_v[i, i] <= quantile(d_on, 0.95))
                    true90_off[i] += Int(quantile(d_off, 0.05) <= B0_v[i, i] <= quantile(d_off, 0.95))
                end
                d_off_ij = @view ir_on._draws[:, 1, 2, 1]
                off90_on += Int(quantile(d_off_ij, 0.05) <= B0_v[2, 1] <= quantile(d_off_ij, 0.95))
            end
            @test all(c -> c / R_mc >= 0.95, pt_on)
            @test all(i -> pt_on[i] >= pt_off[i], 1:n_v)
            # Theoretical Stine median shift is 1 - sqrt(51/58) ≈ 0.062 across all schemes and i = 1:3
            @test all(i -> (med_on_sum[i] - med_off_sum[i]) / R_mc >= 0.04, 1:n_v)
            if !(scheme === :wild && wdist === :rademacher)
                # Rademacher wild (w_t^2 === 1) fixes U*'U* and is inconsistent for h=0 Cholesky Σ bands
                # (Brüggemann et al. 2016, Remark 2.1); :iid, :wild(:mammen), and :block improve sharply
                @test all(i -> (true90_on[i] - true90_off[i]) / R_mc >= 0.12, 1:n_v)
                @test off90_on / R_mc >= 0.78
            end
        end

        # (b) Nominal 90% true-parameter coverage at T=300 for consistent h=0 schemes (:iid, :wild(:mammen), :block)
        T_lg = 300
        for (scheme, wdist) in ((:iid, :rademacher), (:wild, :mammen), (:block, :rademacher))
            cov90 = zeros(Int, n_v)
            off90 = 0
            for rep in 1:R_mc
                rng = Xoshiro(117900 + rep)
                Y_s = zeros(T_lg + 20, n_v)
                for t in 3:(T_lg + 20)
                    e_t = B0_v * randn(rng, n_v)
                    Y_s[t, :] = mu_v .+ A1_v * Y_s[t - 1, :] .+ A2_v * Y_s[t - 2, :] .+ e_t
                end
                m_s = estimate_var(Y_s[21:end, :], p_v)
                ir90 = irf(m_s, 1; method=:cholesky, ci_method=:bootstrap,
                           bootstrap=scheme, wild_dist=wdist, n_boot=250,
                           conf_level=0.90, seed=117900 + rep)
                for i in 1:n_v
                    cov90[i] += Int(ir90.ci_lower[1, i, i] <= B0_v[i, i] <= ir90.ci_upper[1, i, i])
                end
                off90 += Int(ir90.ci_lower[1, 2, 1] <= B0_v[2, 1] <= ir90.ci_upper[1, 2, 1])
            end
            @test all(c -> 0.78 <= c / R_mc <= 0.97, cov90)
            @test 0.78 <= off90 / R_mc <= 0.97
        end
    end
end
