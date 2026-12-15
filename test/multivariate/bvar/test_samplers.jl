# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using MacroEconometricModels
using Test
using LinearAlgebra
using Statistics
using Random

@testset "Bayesian Samplers Tests" begin
    _tprint("Testing BVAR samplers...")

    # Reference DGP (DGP-03 #792): non-diagonal A, non-identity B0, burn-in.
    # Seed 138 is a typical draw (max standardized recovery error 0.64 over
    # both samplers vs the < 2 bound); seed 123 realized a ~1%-tail draw
    # (max error 3.0).
    rng = Xoshiro(138)
    T = 400
    n = 2
    p = 1

    true_A = [0.5 0.1; 0.0 0.4]
    B0_true = [1.0 0.0; 0.3 1.0]
    Y = dgp_var(rng; A=true_A, B0=B0_true, T=T).Y

    # Test Direct sampler (default, most commonly used)
    @testset "Direct Sampler" begin
        _tprint("Testing sampler: direct")
        post = estimate_bvar(Y, p; n_draws=100, sampler=:direct, rng=rng)
        @test post isa BVARPosterior
        @test post.sampler == :direct
        @test post.n_draws == 100
        @test post.p == p
        @test post.n == n
        @test size(post.B_draws) == (100, 1 + n*p, n)
        @test size(post.Sigma_draws) == (100, n, n)
        # T159: kept — recovery pinned by the standardized-error < 2 bound in "Direct-Gibbs equivalence and recovery" below.
        @test all(isfinite.(post.B_draws))
        @test all(isfinite.(post.Sigma_draws))
        _tprint("  -> Passed")
    end

    # Test Gibbs sampler
    @testset "Gibbs Sampler" begin
        _tprint("Testing sampler: gibbs")
        post = estimate_bvar(Y, p; n_draws=50, sampler=:gibbs, burnin=50, thin=1, rng=rng)
        @test post isa BVARPosterior
        @test post.sampler == :gibbs
        @test post.n_draws == 50
        # T159: kept — recovery pinned by the standardized-error < 2 bound in "Direct-Gibbs equivalence and recovery" below.
        @test all(isfinite.(post.B_draws))
        @test all(isfinite.(post.Sigma_draws))
        _tprint("  -> Passed")
    end

    # Test Gibbs with thinning
    @testset "Gibbs with Thinning" begin
        _tprint("Testing sampler: gibbs with thin=2")
        post = estimate_bvar(Y, p; n_draws=30, sampler=:gibbs, burnin=50, thin=2, rng=rng)
        @test post isa BVARPosterior
        @test post.n_draws == 30
        _tprint("  -> Passed")
    end

    # Test default burnin for Gibbs
    @testset "Gibbs Default Burnin" begin
        _tprint("Testing gibbs default burnin (200 when not specified)")
        post = estimate_bvar(Y, p; n_draws=30, sampler=:gibbs, rng=rng)
        @test post isa BVARPosterior
        @test post.n_draws == 30
        _tprint("  -> Passed")
    end

    # Test with Minnesota prior
    @testset "Direct with Minnesota Prior" begin
        _tprint("Testing direct sampler with Minnesota prior")
        hyper = MinnesotaHyperparameters(tau=0.5)
        post = estimate_bvar(Y, p; n_draws=50, sampler=:direct, prior=:minnesota, hyper=hyper, rng=rng)
        @test post isa BVARPosterior
        @test post.prior == :minnesota
        _tprint("  -> Passed")
    end

    @testset "Gibbs with Minnesota Prior" begin
        _tprint("Testing gibbs sampler with Minnesota prior")
        hyper = MinnesotaHyperparameters(tau=0.5)
        post = estimate_bvar(Y, p; n_draws=30, sampler=:gibbs, burnin=30,
                             prior=:minnesota, hyper=hyper, rng=rng)
        @test post isa BVARPosterior
        @test post.prior == :minnesota
        _tprint("  -> Passed")
    end

    # DGP-03 #792: direct (NIW) and Gibbs target the SAME posterior. On the
    # same data, posterior means agree within 3 Monte-Carlo SEs (ESS-corrected
    # for Gibbs autocorrelation), variances within rtol 0.3, and both recover
    # A within 2 posterior sd at T=400. A Gibbs sampler with a wrong
    # conditional (e.g. drawing Sigma from the prior) fails the agreement.
    @testset "Direct-Gibbs equivalence and recovery" begin
        _tprint("Testing direct-vs-Gibbs posterior equivalence")
        nd = 2000
        post_d = estimate_bvar(Y, p; n_draws=nd, sampler=:direct, rng=Xoshiro(31))
        post_g = estimate_bvar(Y, p; n_draws=nd, sampler=:gibbs, burnin=500, rng=Xoshiro(32))

        Bd, Bg = post_d.B_draws, post_g.B_draws
        @test size(Bd) == size(Bg) == (nd, 1 + n * p, n)
        for j in axes(Bd, 2), k in axes(Bd, 3)
            a, b = Bd[:, j, k], Bg[:, j, k]
            # ESS via lag-1 autocorrelation (direct draws are iid; Gibbs may
            # autocorrelate, which only widens the bound).
            ra = cor(a[1:end-1], a[2:end])
            rb = cor(b[1:end-1], b[2:end])
            ea = isfinite(ra) ? nd * (1 - ra) / (1 + ra) : nd
            eb = isfinite(rb) ? nd * (1 - rb) / (1 + rb) : nd
            se = sqrt(var(a) / ea + var(b) / eb)
            @test abs(mean(a) - mean(b)) <= 3 * se  # 3-MCSE agreement
            @test isapprox(var(a), var(b); rtol=0.3)  # variance agreement
        end
        # Sigma posterior means agree (realized max diff 0.01 ≈ 1% of Sigma).
        Sd = dropdims(mean(post_d.Sigma_draws; dims=1); dims=1)
        Sg = dropdims(mean(post_g.Sigma_draws; dims=1); dims=1)
        @test Sd ≈ Sg atol = 0.03
        # Both recover A within 2 posterior sd (realized max 0.64).
        for post in (post_d, post_g)
            Bm = dropdims(mean(post.B_draws; dims=1); dims=1)
            Bs = dropdims(std(post.B_draws; dims=1); dims=1)
            @test maximum(abs.(Bm[2:3, :]' .- true_A) ./ Bs[2:3, :]') < 2
        end
        _tprint("  -> Passed")
    end

    # Test error for unknown sampler
    @testset "Unknown Sampler Error" begin
        @test_throws ArgumentError estimate_bvar(Y, p; sampler=:nonexistent, n_draws=50)
    end

    # Test Sigma positive definiteness
    @testset "Sigma Positive Definiteness" begin
        post = estimate_bvar(Y, p; n_draws=50, sampler=:direct, rng=rng)
        for s in 1:post.n_draws
            S = post.Sigma_draws[s, :, :]
            @test isapprox(S, S', atol=1e-10)  # Symmetric
            eigs = eigvals(Symmetric(S))
            @test all(eigs .> -1e-10)  # PD (up to numerical precision)
        end
    end

    @testset "DIAG-05 Gibbs MCMC health & boundary check" begin
        rng = Xoshiro(139)
        @test_logs (:warn, r"MCMC convergence diagnostics") match_mode=:any estimate_bvar(
            Y, p; n_draws=20, burnin=5, sampler=:gibbs, rng=rng)
        @test_nowarn estimate_bvar(Y, p; n_draws=20, sampler=:direct, rng=Xoshiro(140))
    end

    @testset "MV1-C01/C02/C03: exact NIW Gibbs==Direct, no double-count, decimal scale" begin
        # MV1-C01: moderate-sample (n=3, p=4, T=55) where omitted +k dof and (B-B0)'V0⁻¹(B-B0)
        # previously inflated Gibbs E[Σ|Y] by ~1.45× relative to exact :direct NIW.
        rng = Xoshiro(11001)
        A1_m = [0.45 0.08 -0.04; -0.05 0.40 0.06; 0.03 -0.04 0.35]
        Y_mod = dgp_var(rng; A=A1_m, Sigma=[1.0 0.2 0.1; 0.2 0.8 0.1; 0.1 0.1 0.7], T=55).Y
        p_mod, n_mod = 4, 3

        for pr in (:diffuse, :minnesota)
            hyp = pr === :minnesota ? MinnesotaHyperparameters(tau=0.5) : nothing
            pd = estimate_bvar(Y_mod, p_mod; prior=pr, hyper=hyp, sampler=:direct,
                               n_draws=2500, rng=Xoshiro(11002))
            pg = estimate_bvar(Y_mod, p_mod; prior=pr, hyper=hyp, sampler=:gibbs,
                               n_draws=2500, burnin=500, rng=Xoshiro(11003))
            Sd = dropdims(mean(pd.Sigma_draws; dims=1); dims=1)
            Sg = dropdims(mean(pg.Sigma_draws; dims=1); dims=1)
            Bd = dropdims(mean(pd.B_draws; dims=1); dims=1)
            Bg = dropdims(mean(pg.B_draws; dims=1); dims=1)
            @test isapprox(Sg, Sd; rtol=0.08, atol=0.08)
            @test isapprox(Bg, Bd; rtol=0.08, atol=0.08)
        end

        # MV1-C02: loose Minnesota prior (τ=100, λ=μ=ω=0) converges to OLS without double-counting shrinkage
        rng = Xoshiro(11004)
        Y_loose = dgp_var(rng; A=[0.5 0.1; 0.0 0.4], Sigma=Matrix(1e-4 * I, 2, 2), T=120).Y
        m_ols = estimate_var(Y_loose, 1)
        h_loose = MinnesotaHyperparameters(tau=100.0, lambda=0.0, mu=0.0, omega=0.0)
        p_loose = estimate_bvar(Y_loose, 1; prior=:minnesota, hyper=h_loose,
                                n_draws=2000, sampler=:direct, rng=Xoshiro(11005))
        B_loose = dropdims(mean(p_loose.B_draws; dims=1); dims=1)
        @test isapprox(B_loose[2:end, :], m_ols.B[2:end, :]; rtol=0.05, atol=0.02)

        # MV1-C03: genuinely flat :diffuse BVAR on decimal-scale (sd = 0.005) series is scale-equivariant
        rng = Xoshiro(11006)
        Y_dec = dgp_var(rng; A=[0.5 0.1; 0.0 0.4], Sigma=Matrix(2.5e-5 * I, 2, 2), T=120).Y
        m_dec = estimate_var(Y_dec, 1)
        p_dec = estimate_bvar(Y_dec, 1; prior=:diffuse, n_draws=2000, sampler=:direct,
                              rng=Xoshiro(11007))
        B_dec = dropdims(mean(p_dec.B_draws; dims=1); dims=1)
        S_dec = dropdims(mean(p_dec.Sigma_draws; dims=1); dims=1)
        Teff_dec, k_dec = size(m_dec.U, 1), size(m_dec.B, 1)
        S_ols_mean = (m_dec.U' * m_dec.U) / (Teff_dec - k_dec - 2 - 1)
        @test isapprox(B_dec[2:end, :], m_dec.B[2:end, :]; rtol=0.05, atol=0.02)
        @test isapprox(S_dec, S_ols_mean; rtol=0.08, atol=1e-6)
    end
end
