# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# BVAR estimation, samplers, posterior calibration, Minnesota prior, marginal likelihood,
# posterior model extraction, and weighted quantile utilities.

using MacroEconometricModels
using Test
using LinearAlgebra
using Statistics
using Random
using Distributions: loggamma
using StatsAPI

@testset "BVAR Bayesian Parameter Recovery & Estimation" begin
    rng = Xoshiro(42)
    T = 100
    n = 2
    p = 1

    true_A = [0.5 0.1; 0.0 0.4]
    B0_true = [1.0 0.0; 0.3 1.0]
    Y = dgp_var(rng; A=true_A, B0=B0_true, T=T).Y

    @testset "Direct Sampler Parameter Recovery" begin
        post = estimate_bvar(Y, p; n_draws=100, sampler=:direct, rng=rng)
        @test post isa BVARPosterior

        b_vecs, _ = MacroEconometricModels.extract_chain_parameters(post)
        means_arr = vec(mean(b_vecs, dims=1))

        @test abs(means_arr[1]) < 0.5
        @test abs(means_arr[4]) < 0.5
        @test isapprox(means_arr[2], 0.5, atol=0.35)  # A11
        @test isapprox(means_arr[3], 0.1, atol=0.35)  # A12
        @test isapprox(means_arr[5], 0.0, atol=0.35)  # A21
        @test isapprox(means_arr[6], 0.4, atol=0.35)  # A22
    end

    @testset "Gibbs Sampler Smoke Test" begin
        post_gibbs = estimate_bvar(Y, p;
            n_draws=50, sampler=:gibbs, burnin=50, thin=1, rng=rng)
        @test post_gibbs isa BVARPosterior
        @test post_gibbs.n_draws == 50
        @test post_gibbs.sampler == :gibbs
    end

    @testset "Posterior calibration on known truth" begin
        Yc = dgp_var(Xoshiro(4700); A=true_A, B0=B0_true, T=200).Y
        post_c = estimate_bvar(Yc, 1; n_draws=1000, sampler=:direct,
                               rng=Xoshiro(4701))

        for j in axes(post_c.B_draws, 2), k in axes(post_c.B_draws, 3)
            x = post_c.B_draws[:, j, k]
            r1 = cor(x[1:end-1], x[2:end])
            ess = isfinite(r1) ? 1000 * (1 - r1) / (1 + r1) : 1000
            @test ess >= 200
        end

        for j in axes(post_c.B_draws, 2), k in axes(post_c.B_draws, 3)
            x = post_c.B_draws[:, j, k]
            q = quantile(x, [0.16, 0.84])
            @test 0.7 <= ((q[2] - q[1]) / 2) / std(x) <= 1.4
        end

        slope_truth = [true_A[1, 1], true_A[1, 2], true_A[2, 1], true_A[2, 2]]
        covers = 0
        for s in 1:12
            Ys = dgp_var(Xoshiro(9000 + s); A=true_A, B0=B0_true, T=200).Y
            ps = estimate_bvar(Ys, 1; n_draws=500, sampler=:direct,
                               rng=Xoshiro(9100 + s))
            bv, _ = MacroEconometricModels.extract_chain_parameters(ps)
            for (idx, tr) in zip([2, 3, 5, 6], slope_truth)
                qq = quantile(bv[:, idx], [0.15, 0.85])
                covers += (qq[1] <= tr <= qq[2])
            end
        end
        @test 0.5 <= covers / 48 <= 0.9

        bir = irf(post_c, 10; method=:cholesky, quantiles=[0.05, 0.5, 0.95])
        TH = true_var_irf([true_A], cholesky(Symmetric(B0_true * B0_true')).L, 10)
        lo, hi = bir.quantiles[:, :, :, 1], bir.quantiles[:, :, :, 3]
        @test sum(lo[h, i, j] <= TH[h, i, j] <= hi[h, i, j]
                  for h in 1:10, i in 1:n, j in 1:n) / 40 >= 0.7
    end

    @testset "Reproducibility" begin
        rng = Xoshiro(77777)
        Y_rep = dgp_var(rng; A=0.5 * Matrix{Float64}(I, 2, 2),
                        B0=Matrix{Float64}(I, 2, 2), T=80).Y
        post1 = estimate_bvar(Y_rep, 1; n_draws=50, sampler=:direct, rng=Xoshiro(88888))
        post2 = estimate_bvar(Y_rep, 1; n_draws=50, sampler=:direct, rng=Xoshiro(88888))
        @test post1.B_draws ≈ post2.B_draws
        @test post1.Sigma_draws ≈ post2.Sigma_draws
    end

    @testset "Numerical Stability - Near-Collinear Data" begin
        rng = Xoshiro(11111)
        T_nc, n_nc = 80, 3
        Y_nc = randn(rng, T_nc, n_nc)
        Y_nc[:, 3] = Y_nc[:, 1] + 0.01 * randn(rng, T_nc)
        post_nc = estimate_bvar(Y_nc, 1; n_draws=50, sampler=:direct, rng=rng)
        @test post_nc isa BVARPosterior
        @test all(isfinite.(post_nc.B_draws))
    end

    @testset "Edge Cases" begin
        rng = Xoshiro(22222)
        Y_single = randn(rng, 80, 1)
        post_single = estimate_bvar(Y_single, 1; n_draws=50, rng=rng)
        @test post_single isa BVARPosterior
        @test size(post_single.B_draws, 2) == 2
        @test size(post_single.B_draws, 3) == 1
    end

    @testset "Posterior Draws Structure" begin
        rng = Xoshiro(33333)
        Y_diag = dgp_var(rng; A=0.5 * Matrix{Float64}(I, 2, 2),
                         B0=Matrix{Float64}(I, 2, 2), T=80).Y
        post_diag = estimate_bvar(Y_diag, 1; n_draws=50, sampler=:direct, rng=rng)

        @test post_diag.n_draws == 50
        @test post_diag.p == 1
        @test post_diag.n == 2
        @test all(isfinite.(post_diag.B_draws))
        @test all(isfinite.(post_diag.Sigma_draws))

        for s in 1:post_diag.n_draws
            S = post_diag.Sigma_draws[s, :, :]
            @test isapprox(S, S', atol=1e-10)
            @test all(eigvals(Symmetric(S)) .> -1e-10)
        end

        b_vecs, _ = MacroEconometricModels.extract_chain_parameters(post_diag)
        mean_b = vec(mean(b_vecs, dims=1))
        @test all(abs.(mean_b) .< 10.0)
    end

    @testset "Posterior Model Extraction" begin
        rng = Xoshiro(44444)
        Y_post = dgp_var(rng; A=0.5 * Matrix{Float64}(I, 2, 2),
                         B0=Matrix{Float64}(I, 2, 2), T=80).Y
        post = estimate_bvar(Y_post, 1; n_draws=50, rng=rng)

        mean_model = posterior_mean_model(post; data=Y_post)
        @test mean_model isa VARModel
        @test mean_model.B == dropdims(mean(post.B_draws; dims=1); dims=1)
        @test mean_model.Sigma == dropdims(mean(post.Sigma_draws; dims=1); dims=1)

        med_model = posterior_median_model(post; data=Y_post)
        @test med_model isa VARModel
        @test med_model.B == dropdims(median(post.B_draws; dims=1); dims=1)
        @test med_model.Sigma == dropdims(median(post.Sigma_draws; dims=1); dims=1)

        @test_throws MethodError posterior_mean_model(post, 1, 2; data=Y_post)

        # Default data kwarg uses post.data
        mean_m = posterior_mean_model(post)
        med_m = posterior_median_model(post)
        @test mean_m.B == dropdims(mean(post.B_draws; dims=1); dims=1)
        @test med_m.B == dropdims(median(post.B_draws; dims=1); dims=1)
        @test size(mean_m.B) == size(med_m.B)
        @test size(mean_m.Sigma) == size(med_m.Sigma)
    end

    @testset "Minnesota prior with BVAR & edge cases" begin
        rng = Xoshiro(99887)
        Y_mn = randn(rng, 80, 2)
        hyper = MinnesotaHyperparameters(tau=0.2, decay=2.0, omega=0.5)
        post_mn = estimate_bvar(Y_mn, 1; prior=:minnesota, hyper=hyper, n_draws=100, rng=rng)
        @test post_mn isa BVARPosterior
        @test post_mn.prior == :minnesota

        hyper_no_soc = MinnesotaHyperparameters(tau=0.5, decay=2.0, lambda=0.0, mu=0.0, omega=0.5)
        post_no_soc = estimate_bvar(Y_mn, 1; prior=:minnesota, hyper=hyper_no_soc, n_draws=50, rng=rng)
        @test all(isfinite.(post_no_soc.B_draws))

        hyper_tight = MinnesotaHyperparameters(tau=0.01, decay=2.0, omega=0.5)
        post_tight = estimate_bvar(Y_mn, 1; prior=:minnesota, hyper=hyper_tight, n_draws=50, rng=rng)
        @test all(isfinite.(post_tight.B_draws))

        hyper_loose = MinnesotaHyperparameters(tau=10.0, decay=1.0, omega=1.0)
        post_loose = estimate_bvar(Y_mn, 1; prior=:minnesota, hyper=hyper_loose, n_draws=50, rng=rng)
        @test all(isfinite.(post_loose.B_draws))
    end

    @testset "BVAR sampler variants" begin
        rng = Xoshiro(99886)
        Y_sv = randn(rng, 60, 2)

        post_direct = estimate_bvar(Y_sv, 1; sampler=:direct, n_draws=50, rng=rng)
        @test post_direct isa BVARPosterior
        @test post_direct.sampler == :direct

        post_gibbs = estimate_bvar(Y_sv, 1; sampler=:gibbs, n_draws=50, burnin=100, rng=rng)
        @test post_gibbs isa BVARPosterior
        @test post_gibbs.sampler == :gibbs

        @test_throws ArgumentError estimate_bvar(Y_sv, 1; sampler=:nonexistent, n_draws=50)
    end

    @testset "BVARPosterior show, size, length, varnames" begin
        post = estimate_bvar(Y, 1; n_draws=50, sampler=:direct, rng=rng)
        out = sprint(show, post)
        @test occursin("Bayesian VAR", out)
        @test occursin("Parameter", out)
        @test occursin("Mean", out)
        @test occursin("Std.Dev.", out)
        @test occursin("16%", out)
        @test occursin("50%", out)
        @test occursin("84%", out)
        @test occursin("Posterior Mean", out)

        hdr_lines = filter(l -> occursin("Parameter", l) && occursin("Std.Dev.", l), split(out, '\n'))
        @test !isempty(hdr_lines)
        hdr = first(hdr_lines)
        @test issorted([findfirst(tok, hdr).start for tok in ("Parameter", "Mean", "Std.Dev.", "16%", "50%", "84%")])
        @test occursin(r"\d+\.\d{4}", out)
        @test !occursin(r"-0\.0+(?![0-9])", out)

        rep95 = sprint(io -> report(io, post; conf_level=0.95))
        hdr95_lines = filter(l -> occursin("Parameter", l) && occursin("Std.Dev.", l), split(rep95, '\n'))
        @test !isempty(hdr95_lines)
        hdr95 = first(hdr95_lines)
        @test issorted([findfirst(tok, hdr95).start for tok in ("Parameter", "Mean", "Std.Dev.", "2.5%", "50%", "97.5%")])

        post_vn = estimate_bvar(Y, 1; n_draws=50, sampler=:direct, rng=Xoshiro(50003),
                                varnames=["GDP", "Inflation"])
        out_vn = sprint(show, post_vn)
        @test occursin("GDP", out_vn)
        @test occursin("Inflation", out_vn)
        @test post_vn.varnames == ["GDP", "Inflation"]
        @test varnames(post) isa Vector{String}
        @test length(varnames(post)) == 2
        @test varnames(post_vn) == ["GDP", "Inflation"]

        @test Base.length(post) == 50
        @test Base.size(post, 1) == 50
        @test_throws ArgumentError Base.size(post, 2)
        @test_throws ArgumentError Base.size(post, 3)
    end

    @testset "process_posterior_samples canonical signature" begin
        rng = Xoshiro(50005)
        post = estimate_bvar(Y, 1; n_draws=40, sampler=:direct, rng=rng)

        results, n_samples = MacroEconometricModels.process_posterior_samples(
            post,
            (m, Q, h) -> MacroEconometricModels.compute_irf(m, Q, h);
            horizon=5, method=:cholesky
        )
        @test n_samples == 40
        @test length(results) == 40
        @test_throws MethodError MacroEconometricModels.process_posterior_samples(
            post, post.p, post.n,
            (m, Q, h) -> MacroEconometricModels.compute_irf(m, Q, h);
            horizon=5, method=:cholesky
        )
    end

    @testset "compute_posterior_quantiles central=:median and threaded paths" begin
        rng = Xoshiro(50008)
        samples = randn(rng, Float64, 100, 5, 3)
        q_vec = [0.16, 0.5, 0.84]

        q_out, m_out = MacroEconometricModels.compute_posterior_quantiles(
            samples, q_vec; central=:median)
        @test size(q_out) == (5, 3, 3)
        @test size(m_out) == (5, 3)
        for i in 1:5, j in 1:3
            @test m_out[i, j] ≈ median(samples[:, i, j])
            @test q_out[i, j, 1] <= q_out[i, j, 2] <= q_out[i, j, 3]
        end

        _, m_out2 = MacroEconometricModels.compute_posterior_quantiles(
            samples, q_vec; central=:mean)
        for i in 1:5, j in 1:3
            @test m_out2[i, j] ≈ mean(samples[:, i, j])
        end

        # Threaded path: prod(other_dims) = 50 * 5 * 5 = 1250 > 1000
        rng = Xoshiro(7020)
        samples_lg = randn(rng, 30, 50, 5, 5)
        qt, mt = MacroEconometricModels.compute_posterior_quantiles(samples_lg, q_vec; threaded=true)
        qs, ms = MacroEconometricModels.compute_posterior_quantiles(samples_lg, q_vec; threaded=false)
        @test size(qt) == (50, 5, 5, 3)
        @test size(mt) == (50, 5, 5)
        @test qt ≈ qs
        @test mt ≈ ms

        weights = rand(rng, 30)
        weights ./= sum(weights)
        wq_t, wm_t = zeros(50, 5, 5, 3), zeros(50, 5, 5)
        wq_s, wm_s = zeros(50, 5, 5, 3), zeros(50, 5, 5)
        MacroEconometricModels.compute_weighted_quantiles_threaded!(wq_t, wm_t, samples_lg, weights, q_vec)
        MacroEconometricModels.compute_weighted_quantiles!(wq_s, wm_s, samples_lg, weights, q_vec)
        @test wq_t ≈ wq_s
        @test wm_t ≈ wm_s
    end

    @testset "log_marginal_likelihood" begin
        rng = Xoshiro(50010)
        Y_lml = randn(rng, 80, 2)

        hyper = MinnesotaHyperparameters(tau=0.5, decay=2.0, omega=0.5)
        ml = log_marginal_likelihood(Y_lml, 1, hyper)
        @test isfinite(ml)
        @test ml isa Float64

        hyper2 = MinnesotaHyperparameters(tau=5.0, decay=2.0, omega=0.5)
        ml2 = log_marginal_likelihood(Y_lml, 1, hyper2)
        @test isfinite(ml2)
        @test ml != ml2

        best_hyper = MacroEconometricModels.optimize_hyperparameters(Y_lml, 1; grid_size=5)
        @test best_hyper isa MinnesotaHyperparameters
        @test best_hyper.tau > 0

        best_full, best_ml = MacroEconometricModels.optimize_hyperparameters_full(
            Y_lml, 1;
            tau_grid=range(0.1, 2.0, length=3),
            lambda_grid=[1.0, 5.0],
            mu_grid=[1.0, 2.0]
        )
        @test best_full isa MinnesotaHyperparameters
        @test isfinite(best_ml)
        @test best_ml == log_marginal_likelihood(Y_lml, 1, best_full)

        # F-02 regression: exact Normal-Inverse-Wishart marginal likelihood via matrictint
        _matrictint(S, df, XXi) = begin
            kk = size(XXi, 1); ny = size(S, 1)
            cx = cholesky(Symmetric(XXi)).U; cs = cholesky(Symmetric(S)).U
            w1 = 0.5*kk*ny*log(2π) + ny*sum(log.(diag(cx)))
            lgg = sum(loggamma(0.5*(df + 1 - j)) for j in 1:ny)
            w1 + (-df*sum(log.(diag(cs))) + 0.5*df*ny*log(2) + ny*(ny-1)*0.25*log(π) + lgg)
        end
        hyp = MinnesotaHyperparameters(tau=0.5, decay=2.0, omega=0.5)
        Yd, Xd = MacroEconometricModels.gen_dummy_obs(Y_lml, 1, hyp)
        Yeff, Xreg = MacroEconometricModels.construct_var_matrices(Y_lml, 1)
        Teff = size(Yeff, 1); kreg = size(Xreg, 2); n2 = size(Y_lml, 2)
        Yaug, Xaug = vcat(Yeff, Yd), vcat(Xreg, Xd)
        Kpost, Kprior, Td = Xaug'Xaug, Xd'Xd, size(Yd, 1)
        Baug = Kpost \ (Xaug'Yaug); Bpr = Kprior \ (Xd'Yd)
        Spost = (Yaug - Xaug*Baug)' * (Yaug - Xaug*Baug)
        Spr   = (Yd - Xd*Bpr)' * (Yd - Xd*Bpr)
        nupr = Td - kreg; nupost = Teff + nupr
        true_ml = _matrictint(Spost, nupost, inv(Kpost)) - _matrictint(Spr, nupr, inv(Kprior)) -
                  0.5*Teff*n2*log(2π)
        @test isapprox(log_marginal_likelihood(Y_lml, 1, hyp), true_ml; rtol=1e-8)
    end

    @testset "MED-11 & LOW-04: BVAR reproduce preserves hyper/hyperopt & forecast error text" begin
        rng = Xoshiro(11011)
        Y_rep = dgp_var(rng; A=[0.5 0.1; 0.0 0.4], B0=[1.0 0.0; 0.2 1.0], T=100).Y
        h_custom = MinnesotaHyperparameters(tau=0.35, decay=1.5, lambda=2.0, mu=1.5, omega=2.0)
        p_h = estimate_bvar(Y_rep, 1; prior=:minnesota, hyper=h_custom, n_draws=60, seed=11012)
        rep_h = reproduce(p_h)
        @test rep_h.matched
        @test p_h.manifest.settings["hyper"]["tau"] == 0.35

        p_grid = estimate_bvar(Y_rep, 1; prior=:minnesota, hyperopt=:grid, n_draws=60, seed=11013)
        rep_g = reproduce(p_grid)
        @test rep_g.matched
        @test p_grid.manifest.settings["hyperopt"] == "grid"

        # LOW-04: empty-data and all-explosive forecast errors cite forecast(::BVARPosterior), not irf
        p_empty = BVARPosterior{Float64}(p_h.B_draws, p_h.Sigma_draws, p_h.n_draws, p_h.p, p_h.n,
                                         zeros(Float64, 0, p_h.n), p_h.prior, p_h.sampler, p_h.varnames)
        err_empty = try; forecast(p_empty, 4); nothing; catch e; e; end
        @test err_empty isa ArgumentError
        @test occursin("forecast(::BVARPosterior)", err_empty.msg)

        B_expl = copy(p_h.B_draws[1:4, :, :])
        B_expl[:, 2, 1] .= 2.0
        p_expl = BVARPosterior{Float64}(B_expl, p_h.Sigma_draws[1:4, :, :], 4, p_h.p, p_h.n,
                                        p_h.data, p_h.prior, p_h.sampler, p_h.varnames)
        err_expl = try; forecast(p_expl, 4); nothing; catch e; e; end
        @test err_expl isa ConvergenceError
        @test occursin("forecast(::BVARPosterior)", err_expl.msg)
    end
end
