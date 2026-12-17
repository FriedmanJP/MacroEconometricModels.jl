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

const MEM = MacroEconometricModels

if !@isdefined(simulate_svar)
    include(joinpath(TEST_ROOT, "multivariate", "svar", "id_dgps.jl"))
end


@testset "Lewis TVV-ID (#824)" begin
    # Full-T SV recovery tests live in test_nongaussian_mc_slow.jl (:slow tier).

    @testset "moments vanish at truth, not at random Q" begin
        _, _, B0t, Ut = MEM.simulate_tvv_dgp(Xoshiro(101), 2, 1, 10_000; kind=:sv)
        E = Matrix{Float64}(Ut / B0t')  # true unit-variance shocks
        data = (Z=E, n=2, lags=collect(1:5))
        M0 = MEM._lewis_tvv_moments(zeros(1), data)
        Mr = MEM._lewis_tvv_moments([0.7], data)
        n0 = norm(vec(mean(M0; dims=1)))
        nr = norm(vec(mean(Mr; dims=1)))
        @test n0 < 0.5 * nr   # truth an order below a 40° rotation
        @test nr > 0.1        # wrong Q gives materially nonzero moments
        @test n0 < 0.5
    end

    @testset "determinism" begin
        Y, _, _, _ = generate_tvv_var(; Tobs=2000, rng=Xoshiro(106))
        m = MEM.estimate_var(Y, 1)
        r1 = MEM.identify_lewis_tvv(m; n_starts=3, rng=Xoshiro(107))
        r2 = MEM.identify_lewis_tvv(m; n_starts=3, rng=Xoshiro(107))
        @test r1.B0 == r2.B0
    end

    @testset "weighting modes" begin
        Y, _, _, _ = generate_tvv_var(; Tobs=2000, rng=Xoshiro(108))
        m = MEM.estimate_var(Y, 1)
        for w in (:one_step, :two_step, :cue)
            r = MEM.identify_lewis_tvv(m; weighting=w, n_starts=2, rng=Xoshiro(109))
            @test MEM.check_orthogonal(r.Q)
            @test isfinite(r.J)
            @test r.J >= 0  # T159: Hansen J statistic (exact, by construction)
        end
        @test_throws ArgumentError MEM.identify_lewis_tvv(m; weighting=:bogus)
    end

    @testset "weak-ID flag (both sides)" begin
        # Homoskedastic Gaussian DGP -> weak
        B0h = [1.0 0.3; 0.2 1.0]
        Yh, _ = simulate_svar(B0h, [0.4 * Matrix{Float64}(I, 2, 2)]; Tobs=2000, rng=Xoshiro(110))
        mh = MEM.estimate_var(Yh, 1)
        rh = MEM.identify_lewis_tvv(mh; n_starts=3, rng=Xoshiro(111))
        @test rh.weak_id == true
        @test occursin("weak identification", rh.message)
        # TVV DGP -> identified
        Yt, _, _, _ = generate_tvv_var(; Tobs=2000, rng=Xoshiro(112))
        mt = MEM.estimate_var(Yt, 1)
        rt = MEM.identify_lewis_tvv(mt; n_starts=3, rng=Xoshiro(113))
        @test rt.weak_id == false
    end

    @testset "orthogonality and sign normalization" begin
        Y, _, _, _ = generate_tvv_var(; Tobs=2000, rng=Xoshiro(114))
        m = MEM.estimate_var(Y, 1)
        r = MEM.identify_lewis_tvv(m; n_starts=3, rng=Xoshiro(115))
        @test MEM.check_orthogonal(r.Q)
        @test all(diag(r.B0) .> 0)
        @test r.B0 ≈ MEM.safe_cholesky(m.Sigma) * r.Q
    end

    @testset "input validation" begin
        Y, _, _, _ = generate_tvv_var(; Tobs=500, rng=Xoshiro(116))
        m = MEM.estimate_var(Y, 1)
        @test_throws ArgumentError MEM.identify_lewis_tvv(m; lags=Int[])
        @test_throws ArgumentError MEM.identify_lewis_tvv(m; lags=[1, -1])
        @test_throws ArgumentError MEM.identify_lewis_tvv(m; n_starts=0)
        Ytiny, _, _, _ = generate_tvv_var(; Tobs=50, rng=Xoshiro(117))
        mtiny = MEM.estimate_var(Ytiny, 1)
        @test_throws ArgumentError MEM.identify_lewis_tvv(mtiny)  # < 100 usable obs
    end

    @testset "registry and compute_Q (#826)" begin
        Y, _, _, _ = generate_tvv_var(; Tobs=1500, rng=Xoshiro(118))
        m = MEM.estimate_var(Y, 1)
        @test haskey(MEM.IDENTIFICATION_REGISTRY, :lewis_tvv)
        @test MEM._needs_residuals(:lewis_tvv)
        @test !MEM._is_set_identified(:lewis_tvv)
        @test !MEM._is_partial(:lewis_tvv)
        @test MEM._should_match_columns(:lewis_tvv)
        Q = MEM.compute_Q(m, :lewis_tvv; n_starts=3, rng=Xoshiro(119))
        @test size(Q) == (2, 2)
        @test norm(Q' * Q - I) < 1e-6
        Q2 = MEM.compute_Q(m, :lewis_tvv; n_starts=3, rng=Xoshiro(119))
        @test Q == Q2  # determinism under explicit Xoshiro
        S = MEM.structural_shocks(m, Q)
        @test size(S) == (1499, 2)
        IR = MEM.compute_irf(m, Q, 8)
        @test size(IR) == (8, 2, 2)
        ir = irf(m, 4; method=:lewis_tvv, n_starts=3, rng=Xoshiro(119))
        @test size(ir.values) == (4, 2, 2)
        @test_throws ArgumentError MEM.compute_Q(m, :lewis_tvv; bogus_kw=1)
    end

    @testset "plot_result mixing heatmap / refs" begin
        Y, _, _, _ = generate_tvv_var(; Tobs=1500, rng=Xoshiro(122))
        r = MEM.identify_lewis_tvv(MEM.estimate_var(Y, 1); n_starts=2,
                                   rng=Xoshiro(123))
        p = plot_result(r)
        @test occursin("Mixing Matrix", p.html)
        @test_throws ArgumentError plot_result(r; view=:shocks)
        io = IOBuffer()
        refs(io, r)
        @test occursin("Lewis", String(take!(io)))
    end

    @testset "Wave 5A Lewis TVV regressions (MV3-C3, MV3-H9, MV3-H3)" begin
        # MV3-C3 (a): non-zero population Jacobian at θ=0 on correlated 2-regime DGP & recovery
        let rng = Xoshiro(88301)
            B0t = [1.0 0.4; -0.3 1.0]
            # Normalize shock 2 by 1/√5 so unconditional Cov(E_np) == I_2 (matching identify_lewis_tvv)
            inv_s2 = 1.0 / sqrt(5.0)
            E_np = vcat(randn(rng, 1000, 2) .* [1.0 inv_s2],
                        randn(rng, 1000, 2) .* [1.0 (3.0 * inv_s2)])
            Y_np = zeros(2000, 2)
            u_np = E_np * B0t'
            for t in 2:2000
                Y_np[t, :] = 0.3 .* Y_np[t - 1, :] .+ u_np[t, :]
            end
            m_np = estimate_var(Y_np, 1)
            # Check Jacobian of Lewis moments at θ = 0 on true shocks is strongly non-zero
            E_std = E_np ./ std(E_np; dims=1)
            data_np = (Z=E_std, n=2, lags=collect(1:5))
            J0 = MEM.ForwardDiff.jacobian(
                th -> vec(mean(MEM._lewis_tvv_moments(th, data_np); dims=1)), [0.0])
            @test norm(J0) > 0.25

            r_np = identify_lewis_tvv(m_np; weighting=:two_step, n_starts=4, rng=Xoshiro(88302))
            @test r_np.weak_id == false
            @test MEM._procrustes_distance(r_np.B0, B0t) < 0.35
            # MV3-H3: full joint (θ, vech(L)) vcov & non-collapsing se
            @test size(r_np.vcov) == (4, 4)
            @test all(>(0.0), r_np.se)
            VB_np = MEM._vec_B0_vcov(r_np, m_np)
            @test VB_np !== nothing
            @test maximum(abs.(reshape(sqrt.(diag(VB_np)), 2, 2) - r_np.se)) < 1e-10

            # MV3-H9: genuine :cue weighting runs cleanly and records :cue
            r_cue = identify_lewis_tvv(m_np; weighting=:cue, n_starts=3, rng=Xoshiro(88303))
            @test r_cue.weighting === :cue
            @test isfinite(r_cue.J) && r_cue.J >= 0
            @test MEM.check_orthogonal(r_cue.Q)
        end

        # MV3-C3 (b): proportional time-varying variances MUST trigger weak_id = true
        let rng = Xoshiro(88304)
            B0p = [1.0 0.4; -0.2 1.0]
            E_prop = vcat(0.5 .* randn(rng, 750, 2), 2.0 .* randn(rng, 750, 2))
            Y_prop = Matrix((B0p * E_prop')')
            m_prop = estimate_var(Y_prop, 1)
            r_prop = identify_lewis_tvv(m_prop; n_starts=2, rng=Xoshiro(88305))
            @test r_prop.weak_id == true
        end

        # Global identification at π/4 under symmetric marginal variance dynamics (γ₁(k) ≡ γ₂(k)):
        # cross-product autocovariances E[e_it e_jt e_{i,t-k} e_{j,t-k}] eliminate the spurious
        # 45° root where E[e_it e_jt (e_{i,t-k}^2 - 1)] vanishes identically, and k = 0 omits m^(2).
        let rng = Xoshiro(88306)
            Y_sym, B0_sym, Q0_sym, _ = generate_sv_var(; n=2, Tobs=8000, rng=rng,
                rhos=[0.96, 0.96], sigmas=[0.30, 0.30])
            m_sym = estimate_var(Y_sym, 1)
            L_sym = Matrix{Float64}(MEM.safe_cholesky(m_sym.Sigma))
            E_true = Matrix{Float64}((m_sym.U / L_sym') * Q0_sym)
            data_sym = (Z=E_true, n=2, lags=collect(1:5))
            @test MEM._lewis_n_moments(2, [0, 1, 2]) == 2 * 3 + 1 * 2
            M_0  = MEM._lewis_tvv_moments([0.0], data_sym)
            M_45 = MEM._lewis_tvv_moments([π / 4], data_sym)
            @test norm(vec(mean(M_45; dims=1))) > 0.25
            @test norm(vec(mean(M_0; dims=1))) < 0.25 * norm(vec(mean(M_45; dims=1)))

            r_sym = identify_lewis_tvv(m_sym; n_starts=5, rng=Xoshiro(88307))
            @test r_sym.weak_id == false
            @test MEM.q_distance(r_sym.Q, Q0_sym) < 0.20
            @test MEM._procrustes_distance(r_sym.B0, B0_sym) < 0.25
        end
    end

end
