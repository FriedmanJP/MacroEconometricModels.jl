# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Pure-Julia BVAR Normal-Inverse-Wishart analytic cross-validation (:slow tier):
# 1. Exact closed-form NIW marginal likelihood via Sims's `matrictint` integral
#    matches `log_marginal_likelihood(Y, p, hyper)` to machine precision.
# 2. Direct and Gibbs NIW samplers reproduce the exact analytic posterior moments
#    E[B | Y] = B_post and E[Σ | Y] = S_post / (ν_post - n - 1).

using Test
using MacroEconometricModels
using LinearAlgebra, Random, Statistics
using Distributions: loggamma

const _NIW_MEM = MacroEconometricModels

# Sims's `matrictint`: log integral of the Normal-Inverse-Wishart kernel
function _niw_matrictint(S::AbstractMatrix, df::Real, XXi::AbstractMatrix)
    k = size(XXi, 1)
    ny = size(S, 1)
    cx = cholesky(Symmetric(XXi)).U
    cs = cholesky(Symmetric(S)).U
    w1 = 0.5 * k * ny * log(2π) + ny * sum(log.(diag(cx)))
    lgg = sum(loggamma.(0.5 .* (df .+ collect(0:-1:(1 - ny)))))
    w2 = -df * sum(log.(diag(cs))) + 0.5 * df * ny * log(2) +
         ny * (ny - 1) * 0.25 * log(π) + lgg
    return w1 + w2
end

@testset "BVAR Analytic NIW Posterior & Marginal Likelihood Cross-Check (:slow)" begin
    rng = Xoshiro(20260623)
    A1 = [0.45 0.08 -0.05; -0.06 0.40 0.07; 0.04 -0.05 0.35]
    A2 = [0.10 -0.03 0.02; 0.02 0.12 -0.02; -0.02 0.03 0.08]
    Sigma0 = [1.0 0.25 0.10; 0.25 0.9 0.15; 0.10 0.15 0.8]
    y = dgp_var(rng; A=[A1, A2], Sigma=Sigma0, T=150).Y
    p, n = 2, 3

    @testset "Closed-form NIW log marginal likelihood vs matrictint (F-02)" begin
        hyper = MinnesotaHyperparameters()
        Yd, Xd = _NIW_MEM.gen_dummy_obs(y, p, hyper)
        Yeff, X = _NIW_MEM.construct_var_matrices(y, p)
        Teff, k = size(Yeff, 1), size(X, 2)
        Yaug, Xaug = vcat(Yeff, Yd), vcat(X, Xd)
        Kpost, Kprior = Xaug' * Xaug, Xd' * Xd
        Td = size(Yd, 1)
        Baug = Kpost \ (Xaug' * Yaug)
        Bprior = Kprior \ (Xd' * Yd)
        Spost = (Yaug - Xaug * Baug)' * (Yaug - Xaug * Baug)
        Sprior = (Yd - Xd * Bprior)' * (Yd - Xd * Bprior)
        nu_prior = Td - k
        nu_post = Teff + nu_prior

        our_ml = _NIW_MEM.log_marginal_likelihood(y, p, hyper)
        ref_ml = _niw_matrictint(Spost, nu_post, inv(Kpost)) -
                 _niw_matrictint(Sprior, nu_prior, inv(Kprior)) -
                 0.5 * Teff * n * log(2π)
        @test isfinite(our_ml)
        @test isapprox(our_ml, ref_ml; rtol=1e-11, atol=1e-11)
    end

    @testset "Direct and Gibbs samplers reproduce analytic NIW posterior moments" begin
        Yeff, X = _NIW_MEM.construct_var_matrices(y, p)
        Teff, k = size(Yeff, 1), size(X, 2)

        # (1) Flat Jeffreys :diffuse prior (MV1-C01, MV1-C03): exact analytic NIW moments
        XtX = X' * X
        B_ols = XtX \ (X' * Yeff)
        E_ols = Yeff - X * B_ols
        S_ols = Symmetric(0.5 * (E_ols' * E_ols + (E_ols' * E_ols)'))
        nu_diff = Teff - k
        Sigma_mean_diff = Matrix(S_ols) / (nu_diff - n - 1)

        post_dir = estimate_bvar(y, p; prior=:diffuse, n_draws=20_000, sampler=:direct, rng=Xoshiro(20260623))
        B_emp = dropdims(mean(post_dir.B_draws; dims=1); dims=1)
        S_emp = dropdims(mean(post_dir.Sigma_draws; dims=1); dims=1)
        @test isapprox(B_emp, B_ols; rtol=2e-2, atol=2e-2)
        @test isapprox(S_emp, Sigma_mean_diff; rtol=3e-2, atol=3e-2)

        post_gibbs = estimate_bvar(y, p; prior=:diffuse, n_draws=20_000, sampler=:gibbs, burnin=2000,
                                   rng=Xoshiro(20260623))
        B_gibbs = dropdims(mean(post_gibbs.B_draws; dims=1); dims=1)
        S_gibbs = dropdims(mean(post_gibbs.Sigma_draws; dims=1); dims=1)
        @test isapprox(B_gibbs, B_ols; rtol=3e-2, atol=3e-2)
        @test isapprox(S_gibbs, Sigma_mean_diff; rtol=3e-2, atol=3e-2)

        # (2) Dummy-observation :minnesota prior (MV1-C01, MV1-C02): exact NIW moments matching log_marginal_likelihood
        hyper = MinnesotaHyperparameters()
        Yd, Xd = _NIW_MEM.gen_dummy_obs(y, p, hyper)
        Yaug, Xaug = vcat(Yeff, Yd), vcat(X, Xd)
        B_aug = (Xaug' * Xaug) \ (Xaug' * Yaug)
        E_aug = Yaug - Xaug * B_aug
        S_aug = 0.5 * (E_aug' * E_aug + (E_aug' * E_aug)')
        nu_mn = size(Yaug, 1) - k
        Sigma_mean_mn = S_aug / (nu_mn - n - 1)

        post_mn_dir = estimate_bvar(y, p; prior=:minnesota, hyper=hyper, n_draws=15_000,
                                    sampler=:direct, rng=Xoshiro(20260624))
        post_mn_gib = estimate_bvar(y, p; prior=:minnesota, hyper=hyper, n_draws=15_000,
                                    sampler=:gibbs, burnin=2000, rng=Xoshiro(20260625))
        for post_mn in (post_mn_dir, post_mn_gib)
            Bm = dropdims(mean(post_mn.B_draws; dims=1); dims=1)
            Sm = dropdims(mean(post_mn.Sigma_draws; dims=1); dims=1)
            @test isapprox(Bm, B_aug; rtol=3e-2, atol=3e-2)
            @test isapprox(Sm, Sigma_mean_mn; rtol=3e-2, atol=3e-2)
        end
    end
end
