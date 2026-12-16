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
end
