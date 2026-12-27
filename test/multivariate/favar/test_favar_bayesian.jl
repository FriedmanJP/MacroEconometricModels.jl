# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using LinearAlgebra
using Statistics
using Random
using MacroEconometricModels

@testset "FAVAR — Bayesian Estimation, FFBS, Structural Analysis & Identification" begin

    function make_favar_data(; T_obs=200, N=30, r_true=3, n_key=2, seed=42)
        rng = Random.Xoshiro(seed)
        A = r_true == 2 ? [0.7 0.1; 0.05 0.6] :
            r_true == 3 ? [0.5 0.1 0.0; 0.05 0.5 0.1; 0.0 0.05 0.5] :
            0.5 * Matrix{Float64}(I, r_true, r_true)
        d = dgp_dynamic_factors(rng; A=A, N=N, T=T_obs, idio_sd=0.3)
        return d.X, n_key
    end

    @testset "BayesianFAVARPosterior manual display & estimation dispatches" begin
        rng = Xoshiro(7101)
        T_obs, r, n_key, n_var, p, n_draws = 50, 2, 1, 3, 1, 10
        k = 1 + n_var * p
        bf_man = BayesianFAVARPosterior{Float64}(
            randn(rng, n_draws, k, n_var),
            randn(rng, n_draws, n_var, n_var),
            randn(rng, n_draws, T_obs, r),
            randn(rng, n_draws, 20, r),
            randn(rng, n_draws, 20, n_key),
            randn(rng, T_obs, 20),
            ["X$i" for i in 1:20],
            [1], r, n_key, n_var, p,
            randn(rng, T_obs, n_var),
            ["F1", "F2", "Y1"],
        )
        s_man = sprint(show, bf_man)
        @test length(s_man) > 100 && occursin("Bayesian FAVAR", s_man) && occursin("Equation", s_man)

        # Estimation dimensions
        X, _ = make_favar_data(T_obs=150, N=20, r_true=2)
        bf = estimate_favar(X, [1, 5], 2, 1; method=:bayesian, n_draws=50, burnin=20)
        @test bf isa BayesianFAVARPosterior{Float64}
        @test bf.n_factors == 2 && bf.n_key == 2 && bf.n == 4 && bf.p == 1
        @test size(bf.B_draws) == (50, 5, 4) && size(bf.Sigma_draws) == (50, 4, 4)
        @test size(bf.factor_draws) == (50, 150, 2) && size(bf.loadings_draws) == (50, 20, 2)
        @test size(bf.X_panel) == (150, 20) && size(bf.data) == (150, 4)
        @test length(bf.varnames) == 4 && length(bf.panel_varnames) == 20 && bf.Y_key_indices == [1, 5]

        # MV5-MED-09: documented accessors & exact zero key-column loading leakage
        @test nvars(bf) == 4 && nlags(bf) == 1 && ncoefs(bf) == 5 && effective_nobs(bf) == 149
        @test varnames(bf) == bf.varnames
        @test maximum(abs, bf.loadings_draws[:, bf.Y_key_indices, :]) == 0.0

        # Finite values, non-degeneracy, column indices, matrix Y_key, display, default burnin, _to_bvar_posterior
        X15, _ = make_favar_data(T_obs=100, N=15)
        bf15 = estimate_favar(X15, [1, 3], 2, 1; method=:bayesian, n_draws=30, burnin=10)
        @test all(isfinite, bf15.B_draws) && all(isfinite, bf15.Sigma_draws)
        @test all(isfinite, bf15.factor_draws) && all(isfinite, bf15.loadings_draws)
        @test mean(var(bf15.B_draws; dims=1)) > 0 && mean(var(bf15.Sigma_draws; dims=1)) > 0
        @test mean(var(bf15.factor_draws; dims=1)) > 0 && mean(var(bf15.loadings_draws; dims=1)) > 0

        s_bf = sprint(show, bf15)
        @test length(s_bf) > 100 && occursin("Bayesian FAVAR", s_bf) &&
              occursin("Equation", s_bf) && occursin("Draws", s_bf)

        post = MacroEconometricModels._to_bvar_posterior(bf15)
        @test post isa BVARPosterior{Float64} && post.n_draws == 30 && post.p == 1 && post.n == 4
        @test post.varnames == bf15.varnames && size(post.B_draws) == size(bf15.B_draws)
        @test size(post.Sigma_draws) == size(bf15.Sigma_draws)

        X20, _ = make_favar_data(T_obs=100, N=20)
        bf_idx = estimate_favar(X20, [3, 10], 2, 1; method=:bayesian, n_draws=30, burnin=10)
        @test bf_idx isa BayesianFAVARPosterior{Float64} && bf_idx.Y_key_indices == [3, 10] && bf_idx.n_key == 2
        bf_mat = estimate_favar(X20, X20[:, [2, 7]], 2, 1; method=:bayesian, n_draws=30, burnin=10)
        @test bf_mat isa BayesianFAVARPosterior{Float64} && bf_mat.n_factors == 2 && bf_mat.n_key == 2

        bf_def = estimate_favar(X15, [1, 2], 2, 1; method=:bayesian, n_draws=30, burnin=0)
        @test bf_def isa BayesianFAVARPosterior{Float64} && size(bf_def.B_draws, 1) == 30
    end

    @testset "Bayesian FAVAR draws (B,Σ) and FFBS factors (T093 #192)" begin
        rng = Random.Xoshiro(11)
        d = dgp_dynamic_factors(rng; A=[0.7 0.0; 0.0 0.7], N=12, T=120, idio_sd=0.5)
        bf = estimate_favar(d.X, [1, 2], 2, 1; method=:bayesian, n_draws=120, burnin=80, seed=11)

        @test mean(var(bf.B_draws; dims=1)) > 1e-3 && mean(var(bf.Sigma_draws; dims=1)) > 1e-6
        @test all(isfinite, bf.B_draws) && all(isfinite, bf.Sigma_draws) && all(isfinite, bf.factor_draws)

        acs = [cor(bf.factor_draws[s, 2:end, 1], bf.factor_draws[s, 1:end-1, 1])
               for s in 1:size(bf.factor_draws, 1)]
        @test mean(acs) > 0.4

        # FFBS incorporates known per-t drift
        Tt = 60
        Fdraw = MacroEconometricModels._favar_ffbs(
            zeros(Tt, 3), [1.0 0.0; 0.0 1.0; 0.5 0.5], [zeros(2, 2)],
            Matrix(1e-4I, 2, 2), fill(1e6, 3), 2, 1, fill(2.0, Tt, 2), Random.Xoshiro(5))
        @test mean(Fdraw) ≈ 2.0 atol=0.3
    end

    @testset "Bayesian FAVAR Structural Analysis (IRF, FEVD, Panel IRF)" begin
        Xb, _ = make_favar_data(T_obs=150, N=20, r_true=2)
        bfavar = estimate_favar(Xb, [1, 5], 2, 1; method=:bayesian, n_draws=60, burnin=20, seed=320)

        irf_aug = irf(bfavar, 10)
        @test irf_aug isa BayesianImpulseResponse{Float64} && irf_aug.horizon == 10
        @test size(irf_aug.point_estimate) == (10, 4, 4)
        @test length(irf_aug.variables) == 4 && length(irf_aug.shocks) == 4
        @test all(isfinite, irf_aug.point_estimate)
        for i in 1:4
            @test irf_aug.point_estimate[1, i, i] > 0
        end

        fevd_result = fevd(bfavar, 10)
        @test fevd_result isa BayesianFEVD{Float64} && fevd_result.horizon == 10
        @test all(isfinite, fevd_result.point_estimate)
        for h in 1:10, v in 1:4
            @test sum(fevd_result.point_estimate[v, :, h]) ≈ 1.0 atol=1e-10
        end

        panel_irf = irf(bfavar, irf_aug)
        @test panel_irf isa BayesianImpulseResponse{Float64}
        @test size(panel_irf.point_estimate) == (10, 20, 4)
        @test panel_irf.variables == bfavar.panel_varnames && all(isfinite, panel_irf.point_estimate)

        # Key variable override
        r, n_key = bfavar.n_factors, bfavar.n_key
        n_aug = r + n_key
        for (k_idx, panel_idx) in enumerate(bfavar.Y_key_indices)
            var_idx = r + k_idx
            for h in 1:10, j in 1:4
                @test panel_irf.point_estimate[h, panel_idx, j] == irf_aug.point_estimate[h, var_idx, j]
            end
        end

        # MV5-H01 & MV5-C04: per-draw loadings propagation in raw panel units (σ_X)
        Lambda_mean = dropdims(mean(bfavar.loadings_draws, dims=1), dims=1)
        Lambda_y_mean = dropdims(mean(bfavar.lambda_y_draws, dims=1), dims=1)
        σ_Xb = max.(vec(std(Xb; dims=1)), 1e-10)
        key_set = Set(bfavar.Y_key_indices)
        @test size(bfavar.lambda_y_draws) == (size(bfavar.loadings_draws, 1), 20, n_key)
        @test irf_aug._draws !== nothing
        n_rep = size(irf_aug._draws, 1)
        n_ld = size(bfavar.loadings_draws, 1)
        nonkey = setdiff(1:20, collect(key_set))
        for i in nonkey
            for h in 1:10, j in 1:4
                vals_draw = [σ_Xb[i] * (
                    dot(bfavar.loadings_draws[mod1(s, n_ld), i, :], irf_aug._draws[s, h, 1:r, j]) +
                    dot(bfavar.lambda_y_draws[mod1(s, n_ld), i, :], irf_aug._draws[s, h, (r+1):n_aug, j]))
                    for s in 1:n_rep]
                @test isapprox(panel_irf.point_estimate[h, i, j], median(vals_draw); atol=1e-10)
            end
        end
        # Per-draw credible bands capture loading uncertainty (strictly wider than mean-loading plug-in)
        free_nonanchor = nonkey[3:end]
        q_lo_idx, q_hi_idx = 1, length(panel_irf.quantile_levels)
        width_joint = mean(panel_irf.quantiles[:, free_nonanchor, :, q_hi_idx] .-
                           panel_irf.quantiles[:, free_nonanchor, :, q_lo_idx])
        widths_fixed = Float64[]
        for i in free_nonanchor, h in 1:10, j in 1:4
            v_fix = [σ_Xb[i] * (
                dot(Lambda_mean[i, :], irf_aug._draws[s, h, 1:r, j]) +
                dot(Lambda_y_mean[i, :], irf_aug._draws[s, h, (r+1):n_aug, j]))
                for s in 1:n_rep]
            push!(widths_fixed, quantile(v_fix, panel_irf.quantile_levels[q_hi_idx]) -
                                quantile(v_fix, panel_irf.quantile_levels[q_lo_idx]))
        end
        @test width_joint > mean(widths_fixed)
        @test any(abs.(Lambda_y_mean[nonkey, :]) .> 1e-3)

        # MV5-C04: rescaling a non-key panel series scales its Bayesian panel IRF proportionally
        Xb_sc = copy(Xb); Xb_sc[:, 6] .*= 50.0
        bf_sc = estimate_favar(Xb_sc, [1, 5], 2, 1; method=:bayesian, n_draws=60, burnin=20, seed=320)
        pir_sc = irf(bf_sc, 6; space=:panel)
        @test pir_sc.point_estimate[1:6, 6, :] ≈ 50.0 .* panel_irf.point_estimate[1:6, 6, :] rtol=1e-5
    end

    @testset "Bayesian FAVAR randn! shock buffers (#210 box D)" begin
        for (shape, mk) in ((5, () -> Vector{Float64}(undef, 5)),
                            ((4, 3), () -> Matrix{Float64}(undef, 4, 3)))
            a = shape isa Tuple ? randn(Random.Xoshiro(9), Float64, shape...) :
                                  randn(Random.Xoshiro(9), Float64, shape)
            b = mk(); randn!(Random.Xoshiro(9), b)
            @test a == b
        end

        ffbs_args = (zeros(40, 3), [1.0 0.0; 0.0 1.0; 0.5 0.5], [0.5 .* Matrix{Float64}(I, 2, 2)],
                     Matrix(0.1I, 2, 2), fill(1.0, 3), 2, 1, fill(0.3, 40, 2))
        F1 = MacroEconometricModels._favar_ffbs(ffbs_args..., Random.Xoshiro(123))
        F2 = MacroEconometricModels._favar_ffbs(ffbs_args..., Random.Xoshiro(123))
        @test F1 == F2 && all(isfinite, F1)

        X = dgp_dynamic_factors(Random.Xoshiro(11); A=[0.7 0.0; 0.0 0.7], N=10, T=100, idio_sd=0.5).X
        bf1 = estimate_favar(X, [1, 2], 2, 1; method=:bayesian, n_draws=40, burnin=25, seed=54321)
        bf2 = estimate_favar(X, [1, 2], 2, 1; method=:bayesian, n_draws=40, burnin=25, seed=54321)
        @test bf1.B_draws == bf2.B_draws && bf1.Sigma_draws == bf2.Sigma_draws
        @test bf1.factor_draws == bf2.factor_draws && bf1.loadings_draws == bf2.loadings_draws
        @test all(isfinite, bf1.B_draws) && all(isfinite, bf1.factor_draws)
    end

    @testset "#528 factor-scale identification" begin
        T_obs, N, r, p = 60, 8, 2, 2
        X = dgp_dynamic_factors(Random.Xoshiro(528); A=0.6 * Matrix{Float64}(I, r, r),
                                N=N, T=T_obs, idio_sd=0.5).X
        bf = estimate_favar(X, [5], r, p; method=:bayesian, n_draws=60, burnin=30, seed=528)

        Ir = Matrix{Float64}(I, r, r)
        @test maximum(maximum(abs, bf.loadings_draws[d, 1:r, 1:r] - Ir)
                      for d in 1:size(bf.loadings_draws, 1)) == 0.0

        B_mean = dropdims(mean(bf.B_draws; dims=1), dims=1)
        @test all(isfinite, B_mean) && maximum(abs, B_mean) < 3.0

        bf2 = estimate_favar(X, [1, 2], r, p; method=:bayesian, n_draws=30, burnin=15)
        @test maximum(maximum(abs, bf2.loadings_draws[d, 3:4, 1:r] - Ir)
                      for d in 1:size(bf2.loadings_draws, 1)) == 0.0

        @test_throws ArgumentError estimate_favar(randn(Random.Xoshiro(528), 40, 3),
                                                  [1, 2], 2, 1; method=:bayesian, n_draws=5, burnin=5)
    end

    @testset "Gibbs posterior-mean loadings vs truth on a BBE-structured DGP" begin
        rng = Random.Xoshiro(909)
        T_f, N, r = 300, 10, 2
        F = zeros(T_f, r)
        for t in 2:T_f
            F[t, :] = 0.6 .* F[t-1, :] .+ randn(rng, r)
        end
        Yk = zeros(T_f)
        for t in 2:T_f
            Yk[t] = 0.5 * Yk[t-1] + randn(rng)
        end
        Lf = randn(rng, N - 1, r)
        ly = zeros(N - 1); ly[4] = 3.0
        Xobs = F * Lf' .+ Yk * ly' .+ 0.1 .* randn(rng, T_f, N - 1)
        X = hcat(Yk, Xobs)
        anchor = [2, 3]
        nonkey = setdiff(1:N, [1])

        bf = estimate_favar(X, [1], r, 1; method=:bayesian, n_draws=300, burnin=150, seed=77)
        Lmean = dropdims(mean(bf.loadings_draws, dims=1), dims=1)
        Lymean = dropdims(mean(bf.lambda_y_draws, dims=1), dims=1)

        Xs = vec(std(X, dims=1))
        Lam_s_rot = ((vcat(zeros(1, r), Lf) ./ Xs)) * inv(((vcat(zeros(1, r), Lf) ./ Xs))[anchor, :])
        QA = Matrix(qr(Lam_s_rot[nonkey, :]).Q)
        QB = Matrix(qr(Lmean[nonkey, :]).Q)
        @test opnorm((I - QA * QA') * QB) < 0.1
        @test abs(Lymean[5, 1] - ly[4] / Xs[5]) < 0.05
        @test maximum(abs, Lymean[setdiff(nonkey, [5]), 1]) < 0.075
    end

    @testset "Joint Block-3 FFBS uses Y_key VAR likelihood (A_YF & Sigma_FY) (MV5-C06)" begin
        rng = Xoshiro(9906)
        T_obs = 150
        F = zeros(T_obs); Yk = zeros(T_obs)
        for t in 2:T_obs
            eta = randn(rng)
            F[t] = 0.5 * F[t - 1] + eta
            Yk[t] = 0.9 * F[t - 1] + 0.9 * eta + 0.05 * randn(rng)
        end
        # Very noisy panel (sd=2.0), while Y_key carries near-exact signal of F via A_YF & Sigma_FY
        X = hcat(F .+ 2.0 .* randn(rng, T_obs, 4), Yk)
        bf = estimate_favar(X, [5], 1, 1; method=:bayesian, n_draws=200, burnin=150, seed=1)
        F_post = dropdims(mean(bf.factor_draws; dims=1); dims=1)[:, 1]
        @test abs(cor(F_post, F)) > 0.80
        @test all(isfinite, bf.B_draws) && all(isfinite, bf.Sigma_draws)
    end

    @testset "EMP-100 & EMP-106: forecast(::BayesianFAVARPosterior), slow_indices, burnin=0 & UnitRange" begin
        rng = Xoshiro(100106)
        T_obs, N = 120, 14
        F_true = zeros(T_obs, 2)
        for t in 2:T_obs
            F_true[t, :] = 0.6 .* F_true[t - 1, :] .+ randn(rng, 2)
        end
        L_true = randn(rng, N, 2)
        X = F_true * L_true' .+ 0.35 .* randn(rng, T_obs, N)

        # EMP-106: UnitRange key_indices accepted on both :two_step and :bayesian
        fav_rng = estimate_favar(X, 1:2, 2, 1; method=:two_step)
        @test fav_rng isa FAVARModel{Float64}
        @test fav_rng.Y_key_indices == [1, 2]
        bf_rng = estimate_favar(X, 1:2, 2, 1; method=:bayesian, n_draws=30, burnin=5, seed=106)
        @test bf_rng isa BayesianFAVARPosterior{Float64}
        @test bf_rng.Y_key_indices == [1, 2]

        # EMP-106: burnin=0 is NOT silently overridden to 200
        bf_b0 = estimate_favar(X, [10], 2, 1; method=:bayesian, n_draws=20, burnin=0, seed=106)
        bf_b200 = estimate_favar(X, [10], 2, 1; method=:bayesian, n_draws=20, burnin=200, seed=106)
        @test bf_b0.B_draws != bf_b200.B_draws
        @test_throws ArgumentError estimate_favar(X, [10], 2, 1; method=:bayesian, n_draws=10, burnin=-1)

        # EMP-106: slow_indices pins anchor selection and enforces Λ_y[slow, :] == 0 in every draw
        bf_s1 = estimate_favar(X, [10], 2, 1; method=:bayesian, slow_indices=[1, 2, 3, 4],
                               n_draws=25, burnin=10, seed=106)
        bf_s2 = estimate_favar(X, [10], 2, 1; method=:bayesian, slow_indices=[6, 7, 8, 9],
                               n_draws=25, burnin=10, seed=106)
        @test bf_s1.factor_draws != bf_s2.factor_draws
        @test maximum(abs, bf_s1.lambda_y_draws[:, [1, 2, 3, 4], :]) == 0.0
        @test maximum(abs, bf_s2.lambda_y_draws[:, [6, 7, 8, 9], :]) == 0.0
        @test bf_s1.loadings_draws[1, [1, 2], :] == Matrix{Float64}(I, 2, 2)
        @test bf_s2.loadings_draws[1, [6, 7], :] == Matrix{Float64}(I, 2, 2)

        # EMP-100: posterior predictive forecast(::BayesianFAVARPosterior, h; space=:factor | :panel)
        fc_f = forecast(bf_s1, 4; space=:factor, conf_level=0.90, store_draws=true, seed=7)
        fc_f_dup = forecast(bf_s1, 4; space=:factor, conf_level=0.90, store_draws=true, seed=7)
        @test fc_f isa BVARForecast{Float64}
        @test size(fc_f.forecast) == (4, 3)
        @test fc_f.varnames == bf_s1.varnames
        @test fc_f.forecast == fc_f_dup.forecast
        @test all(fc_f.ci_lower .<= fc_f.forecast .<= fc_f.ci_upper)
        @test fc_f._draws !== nothing && size(fc_f._draws, 2) == 4 && size(fc_f._draws, 3) == 3

        fc_f_med = forecast(bf_s1, 4; space=:factor, point_estimate=:median, seed=7)
        @test fc_f_med.point_estimate === :median

        fc_p = forecast(bf_s1, 4; space=:panel, conf_level=0.90, store_draws=true, seed=7)
        @test fc_p isa BVARForecast{Float64}
        @test size(fc_p.forecast) == (4, N)
        @test fc_p.varnames == bf_s1.panel_varnames
        @test all(fc_p.ci_lower .< fc_p.ci_upper)
        # Key variable panel column matches direct factor-space forecast exactly
        @test isapprox(fc_p.forecast[:, 10], fc_f.forecast[:, 3]; atol=1e-12)

        @test_throws ArgumentError forecast(bf_s1, 0)
        @test_throws ArgumentError forecast(bf_s1, 4; space=:bogus)
        @test_throws ArgumentError forecast(bf_s1, 4; n_draws=0)
    end
end
