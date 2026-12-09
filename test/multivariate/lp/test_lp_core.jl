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

@testset "Local Projections — Core & Covariance" begin

    @testset "Core LP Estimation (Jordà 2005)" begin
        rng = Xoshiro(42)
        T, n, rho = 200, 2, 0.7
        Y = dgp_var(rng; A=[rho 0.0; 0.0 rho], B0=Matrix{Float64}(I, n, n), T=T).Y

        horizon, lags = 10, 4
        model = estimate_lp(Y, 1, horizon; lags=lags, cov_type=:newey_west)

        @test model isa LPModel
        @test model.horizon == horizon
        @test model.lags == lags
        @test length(model.B) == horizon + 1
        @test length(model.vcov) == horizon + 1

        result = irf(model; conf_level=0.95)
        @test result isa LPImpulseResponse
        @test size(result.values) == (horizon + 1, n)
        @test all(result.ci_lower .<= result.values)
        @test all(result.values .<= result.ci_upper)

        # Theoretical IRF for AR(1): φ_h = ρ^h; h=0 ≈ 1 and decays
        @test isapprox(result.values[1, 1], 1.0, atol=0.3)
        @test result.values[end, 1] < result.values[1, 1]
    end

    @testset "LP recovers VAR truth at long T (Plagborg-Møller & Wolf 2021)" begin
        A = [0.6 0.1; 0.2 0.5]
        B0 = [0.5 0.0; 0.2 0.4]
        d = dgp_var(Xoshiro(11); A=A, B0=B0, T=2000)
        m = estimate_lp(d.Y, 1, 8; lags=4)
        r = irf(m)
        truth = true_var_irf(A, B0, 8)[:, :, 1] / B0[1, 1]
        @test maximum(abs, r.values - truth) < 0.1
        @test maximum(abs, cumsum(r.values; dims=1) - cumsum(truth; dims=1)) < 0.25
        cmp = compare_var_lp(d.Y, 8; lags=4)
        @test maximum(abs, cmp.difference[1:5, :, :]) < 0.1
    end

    @testset "Compare LP and VAR IRFs" begin
        rng = Xoshiro(42)
        T, n, horizon = 300, 2, 10
        Y = dgp_var(rng; A=[0.5 0.1; 0.1 0.5], B0=Matrix{Float64}(I, n, n), T=T).Y
        comparison = compare_var_lp(Y, horizon; lags=1)

        @test size(comparison.var_irf) == (horizon, n, n)
        @test size(comparison.lp_irf) == (horizon, n, n)
        @test size(comparison.difference) == (horizon, n, n)
        @test maximum(abs.(comparison.difference)) < 0.3
    end

    @testset "HAC Covariance Estimation & Kernel Weights" begin
        rng = Xoshiro(58)
        T, rho_u = 2000, 0.5
        hac = dgp_hac(rng; rho=rho_u, T=T, k=1)
        u, X = hac.u, hac.X

        V_nw = newey_west(X, u; bandwidth=5, kernel=:bartlett)
        V_white = white_vcov(X, u)

        @test size(V_nw) == (2, 2)
        @test size(V_white) == (2, 2)
        @test issymmetric(V_nw)
        @test issymmetric(V_white)

        # Intercept moments inherit u's autocorrelation; slope moments are MDS
        @test V_nw[1, 1] / V_white[1, 1] ≈ 2.3 rtol=0.25
        @test tr(V_nw) / tr(V_white) ≈ 1.65 rtol=0.2
        @test V_nw[1, 1] ≈ 0.0015 rtol=0.3
        @test V_nw[2, 2] / V_white[2, 2] ≈ 1.0 atol=0.25
        @test tr(V_nw) > 0
        @test tr(V_white) > 0

        bw = optimal_bandwidth_andrews(u)
        @test 0 <= bw < T

        # Kernel weight functions
        @test MacroEconometricModels.kernel_weight(0, 5, :bartlett) == 1.0
        @test MacroEconometricModels.kernel_weight(5, 5, :bartlett) ≈ 1 - 5/6
        @test MacroEconometricModels.kernel_weight(10, 5, :bartlett) == 0.0
        @test MacroEconometricModels.kernel_weight(0, 10, :bartlett) == 1.0
        @test MacroEconometricModels.kernel_weight(10, 10, :bartlett) ≈ 1 - 10/11
        @test MacroEconometricModels.kernel_weight(15, 10, :bartlett) == 0.0
        @test MacroEconometricModels.kernel_weight(0, 10, :parzen) == 1.0
        @test MacroEconometricModels.kernel_weight(15, 10, :parzen) == 0.0
        @test MacroEconometricModels.kernel_weight(0, 10, :quadratic_spectral) == 1.0
        @test MacroEconometricModels.kernel_weight(0, 10, :tukey_hanning) == 1.0
    end

    @testset "White Covariance & HC Variants" begin
        rng = Xoshiro(60606)
        hac_wh = dgp_hac(rng; rho=0.0, T=100, k=2, x_first=true)
        X_wh, u_wh = hac_wh.X, hac_wh.u

        V_white = white_vcov(X_wh, u_wh)
        @test size(V_white) == (3, 3)
        @test V_white ≈ V_white' atol=1e-10
        @test all(diag(V_white) .>= 0)

        rng = Xoshiro(85858)
        hac_hc = dgp_hac(rng; rho=0.0, T=100, k=2, x_first=true)
        X_hc, u_hc = hac_hc.X, hac_hc.u
        for variant in [:hc0, :hc1, :hc2, :hc3]
            V = white_vcov(X_hc, u_hc; variant=variant)
            @test size(V) == (3, 3)
            @test V ≈ V' atol=1e-10
            @test all(diag(V) .>= 0)
        end
        @test tr(white_vcov(X_hc, u_hc; variant=:hc1)) >= tr(white_vcov(X_hc, u_hc; variant=:hc0))
    end

    @testset "Newey-West Prewhitening" begin
        rng = Xoshiro(84848)
        hac_pw = dgp_hac(rng; rho=0.7, T=2000, k=2, x_first=true)
        X_pw, u_pw = hac_pw.X, hac_pw.u

        V_no_pw = newey_west(X_pw, u_pw; bandwidth=5, prewhiten=false)
        V_pw = newey_west(X_pw, u_pw; bandwidth=5, prewhiten=true)

        @test size(V_no_pw) == (3, 3) && size(V_pw) == (3, 3)
        @test V_no_pw ≈ V_no_pw' atol=1e-10
        @test V_pw ≈ V_pw' atol=1e-10
        @test all(diag(V_pw) .>= 0)
        @test all(isfinite.(V_no_pw)) && all(isfinite.(V_pw))

        # Prewhitening de-biases persistent intercept moments while MDS slopes agree
        @test V_pw[1, 1] / V_no_pw[1, 1] ≈ 1.65 rtol=0.2
        @test V_pw[2, 2] / V_no_pw[2, 2] ≈ 1.0 atol=0.1
        @test V_pw[3, 3] / V_no_pw[3, 3] ≈ 1.0 atol=0.1
    end

    @testset "Long-Run Variance and Covariance" begin
        rng = Xoshiro(80808)
        white_noise = randn(rng, 2000)
        lrv_white = MacroEconometricModels.lrvar(white_noise; bandwidth=:andrews)
        @test lrv_white >= 0
        @test isapprox(lrv_white, var(white_noise), rtol=0.1)

        # AR(1) ρ = 0.8 has population LRV = 1/(1 - 0.8)^2 = 25
        persistent = dgp_hac(rng; rho=0.8, T=2000, k=0).u
        lrv_pers = MacroEconometricModels.lrvar(persistent; bandwidth=30)
        @test lrv_pers > var(persistent)
        @test lrv_pers ≈ 25 rtol=0.3

        for kernel in [:bartlett, :parzen, :quadratic_spectral]
            lrv = MacroEconometricModels.lrvar(white_noise; bandwidth=5, kernel=kernel)
            @test isfinite(lrv) && lrv >= 0
            @test lrv ≈ var(white_noise) rtol=0.1
        end

        X = randn(rng, 200, 3)
        lrc = MacroEconometricModels.lrcov(X; bandwidth=5)
        @test size(lrc) == (3, 3)
        @test lrc ≈ lrc' atol=1e-10
        @test all(eigvals(lrc) .>= -1e-10)

        lrv_small = MacroEconometricModels.lrvar(randn(rng, 5))
        @test isfinite(lrv_small) && lrv_small >= 0
    end

    @testset "DriscollKraay Covariance Estimator" begin
        rng = Xoshiro(87878)
        dk_est = MacroEconometricModels.DriscollKraayEstimator(5)
        @test dk_est.bandwidth == 5 && dk_est.kernel == :bartlett
        dk_default = MacroEconometricModels.DriscollKraayEstimator()
        @test dk_default.bandwidth == 0 && dk_default.kernel == :bartlett
        dk_via_create = MacroEconometricModels.create_cov_estimator(:driscoll_kraay, Float64; bandwidth=3)
        @test dk_via_create isa MacroEconometricModels.DriscollKraayEstimator && dk_via_create.bandwidth == 3
        @test_throws ArgumentError MacroEconometricModels.DriscollKraayEstimator(-1)

        T_dk = 200
        hac_dk = dgp_hac(rng; rho=0.0, T=T_dk, k=2, x_first=true)
        X_dk, u_dk = hac_dk.X, hac_dk.u

        V_dk = driscoll_kraay(X_dk, u_dk; bandwidth=5)
        @test size(V_dk) == (3, 3)
        @test V_dk ≈ V_dk' atol=1e-10
        @test all(isfinite.(V_dk))
        @test minimum(eigvals(Symmetric(V_dk))) >= -1e-8
        @test all(diag(V_dk) .> 0)

        V_nw = newey_west(X_dk, u_dk; bandwidth=5)
        @test size(V_dk) == size(V_nw)
        @test all(diag(V_dk) .>= 0) && all(diag(V_nw) .>= 0)

        U_dk = randn(rng, T_dk, 2)
        V_dk_multi = driscoll_kraay(X_dk, U_dk; bandwidth=5)
        @test size(V_dk_multi) == (6, 6)
        @test V_dk_multi ≈ V_dk_multi' atol=1e-10

        # Panel structure with common shock vs independent units
        let rng = Xoshiro(5)
            T_com, N_com = 300, 2
            X_com = hcat(ones(T_com), randn(rng, T_com, 2))
            common_shock = 2.0 * randn(rng, T_com)
            U_com = hcat(common_shock + randn(rng, T_com), common_shock + randn(rng, T_com))
            V_com = driscoll_kraay(X_com, U_com; bandwidth=5)
            @test V_com[1, 4] > 0.005
            U_ind = randn(rng, T_com, N_com)
            V_ind = driscoll_kraay(X_com, U_ind; bandwidth=5)
            @test abs(V_ind[1, 4]) < 0.005
        end

        V_dispatch = MacroEconometricModels.robust_vcov(X_dk, u_dk, dk_est)
        @test V_dispatch ≈ V_dk atol=1e-10

        Y_dk = dgp_var(rng; A=[0.5 0.0; 0.0 0.5], B0=Matrix{Float64}(I, 2, 2), T=T_dk).Y
        model_dk = estimate_lp(Y_dk, 1, 8; lags=2, cov_type=:driscoll_kraay, bandwidth=5)
        @test model_dk isa LPModel
        irf_dk = irf(model_dk)
        @test all(isfinite.(irf_dk.se)) && all(irf_dk.se .>= 0)
        @test all(irf_dk.ci_lower .<= irf_dk.values) && all(irf_dk.values .<= irf_dk.ci_upper)

        for kernel in [:bartlett, :parzen, :quadratic_spectral]
            V_kernel = driscoll_kraay(X_dk, u_dk; bandwidth=5, kernel=kernel)
            @test size(V_kernel) == (3, 3)
            @test V_kernel ≈ V_kernel' atol=1e-10
            @test minimum(eigvals(Symmetric(V_kernel))) >= -1e-8
            @test all(isfinite.(V_kernel)) && all(diag(V_kernel) .> 0)
        end
    end

    @testset "LP with Different Covariance Types & Registry" begin
        rng = Xoshiro(70707)
        Y_cov = dgp_var(rng; A=[0.5 0.0; 0.0 0.5], B0=Matrix{Float64}(I, 2, 2), T=150).Y

        model_white = estimate_lp(Y_cov, 1, 8; lags=2, cov_type=:white)
        @test model_white isa LPModel
        irf_white = irf(model_white)
        @test all(isfinite.(irf_white.se)) && all(irf_white.se .>= 0)
        @test all(irf_white.ci_lower .<= irf_white.values .<= irf_white.ci_upper)

        model_nw = estimate_lp(Y_cov, 1, 8; lags=2, cov_type=:newey_west, bandwidth=5)
        @test model_nw isa LPModel
        irf_nw = irf(model_nw)
        @test all(isfinite.(irf_nw.se)) && all(irf_nw.se .>= 0)
        @test all(irf_nw.ci_lower .<= irf_nw.values .<= irf_nw.ci_upper)

        # Covariance estimator registry
        @test MacroEconometricModels.create_cov_estimator(:newey_west, Float64) isa NeweyWestEstimator
        @test MacroEconometricModels.create_cov_estimator(:white, Float64) isa WhiteEstimator
        @test MacroEconometricModels.create_cov_estimator(:driscoll_kraay, Float64) isa DriscollKraayEstimator
        @test_throws ArgumentError MacroEconometricModels.create_cov_estimator(:unknown, Float64)

        register_cov_estimator!(:newey_west_test, NeweyWestEstimator)
        @test haskey(MacroEconometricModels._COV_REGISTRY, :newey_west_test)
        delete!(MacroEconometricModels._COV_REGISTRY, :newey_west_test)
    end

    @testset "LP Horizon-Aware Bandwidth" begin
        rng = Xoshiro(91001)
        Y_hab = dgp_var(rng; A=[0.7 0.0; 0.0 0.7], B0=Matrix{Float64}(I, 2, 2), T=250).Y

        horizon = 15
        model_hab = estimate_lp(Y_hab, 1, horizon; lags=2, cov_type=:newey_west)
        irf_hab = irf(model_hab; conf_level=0.95)
        @test all(irf_hab.se .> 0) && all(isfinite.(irf_hab.se))
        @test irf_hab.se[11, 2] >= irf_hab.se[2, 2] * 0.5
        @test irf_hab.se[16, 2] >= irf_hab.se[6, 2] * 0.3

        for (ct, bw) in ((:newey_west, 2), (:newey_west, 5), (:white, 0))
            m = bw > 0 ? estimate_lp(Y_hab, 1, horizon; lags=2, cov_type=ct, bandwidth=bw) :
                         estimate_lp(Y_hab, 1, horizon; lags=2, cov_type=ct)
            r = irf(m; conf_level=0.95)
            @test all(isfinite.(r.se)) && all(r.se .>= 0)
        end

        irf_cum = cumulative_irf(irf_hab)
        cum_width = irf_cum.ci_upper .- irf_cum.ci_lower
        @test cum_width[end, 1] >= cum_width[1, 1]
        @test cum_width[end, 2] >= cum_width[1, 2]
    end

    @testset "LP with Cholesky Identification & Multiple Shocks" begin
        rng = Xoshiro(81818)
        A = [0.5 0.1 0.0; 0.1 0.4 0.1; 0.0 0.1 0.3]
        Y_chol = dgp_var(rng; A=A, T=200).Y
        horizon = 10
        models = MacroEconometricModels.estimate_lp_cholesky(Y_chol, horizon; lags=2)
        @test models isa Vector{LPModel{Float64}} && length(models) == 3
        for model in models
            @test model isa LPModel && model.horizon == horizon
            ir = irf(model)
            @test ir isa LPImpulseResponse && size(ir.values, 1) == horizon + 1
        end

        rng = Xoshiro(82828)
        Y_multi = dgp_var(rng; A=[0.5 0.0 0.0; 0.0 0.5 0.0; 0.0 0.0 0.5], T=200).Y
        models_m = MacroEconometricModels.estimate_lp_multi(Y_multi, [1, 2], 8; lags=2)
        @test models_m isa Vector{LPModel{Float64}} && length(models_m) == 2
        irf_single = irf(estimate_lp(Y_multi, 1, 8; lags=2))
        irf_multi_first = irf(models_m[1])
        @test size(irf_multi_first.values) == size(irf_single.values)
        @test irf_multi_first.values ≈ irf_single.values atol=1e-10
    end

    @testset "Direct Core Helpers, Reproducibility & Robustness" begin
        rng = Xoshiro(83838)
        t_start, t_end = MacroEconometricModels.compute_horizon_bounds(100, 5, 4)
        @test t_start == 5 && t_end == 95 && t_end >= t_start
        t_sl, t_el = MacroEconometricModels.compute_horizon_bounds(100, 90, 4)
        @test t_el >= t_sl

        Y_test = randn(rng, 50, 3)
        @test size(MacroEconometricModels.build_response_matrix(Y_test, 3, 5, 40, [1, 2])) == (36, 2)
        @test size(MacroEconometricModels.build_response_matrix(Y_test, 2, 5, 40, [3])) == (36, 1)
        @test MacroEconometricModels.create_cov_estimator(:newey_west, Float64; bandwidth=5).bandwidth == 5
        @test MacroEconometricModels.create_cov_estimator(:white, Float64) isa MacroEconometricModels.WhiteEstimator
        @test MacroEconometricModels.create_cov_estimator(:driscoll_kraay, Float64; bandwidth=3).bandwidth == 3

        # Reproducibility
        A_rep = [0.5 0.0; 0.0 0.5]
        Y1 = dgp_var(Xoshiro(11111); A=A_rep, B0=Matrix{Float64}(I, 2, 2), T=150).Y
        Y2 = dgp_var(Xoshiro(11111); A=A_rep, B0=Matrix{Float64}(I, 2, 2), T=150).Y
        irf1 = irf(estimate_lp(Y1, 1, 10; lags=2))
        irf2 = irf(estimate_lp(Y2, 1, 10; lags=2))
        @test irf1.values ≈ irf2.values && irf1.se ≈ irf2.se

        # Near-collinear regressors
        rng = Xoshiro(22222)
        Y_nc = randn(rng, 200, 3)
        Y_nc[:, 3] = Y_nc[:, 1] + 0.01 * randn(rng, 200)
        model_nc = estimate_lp(Y_nc, 1, 5; lags=2)
        @test model_nc isa LPModel && all(isfinite.(model_nc.B[1]))
        @test all(isfinite.(irf(model_nc).values))

        # Horizon edge cases, response subset & integer promotion
        rng = Xoshiro(88888)
        Y_edge = randn(rng, 100, 2)
        @test_throws ArgumentError estimate_lp(Y_edge, 1, 0; lags=2)
        model_h1 = estimate_lp(Y_edge, 1, 1; lags=2)
        @test model_h1 isa LPModel && model_h1.horizon == 1 && length(model_h1.B) == 2
        @test size(irf(model_h1).values) == (2, 2)
        model_h20 = estimate_lp(Y_edge, 1, 20; lags=2)
        @test model_h20 isa LPModel && size(irf(model_h20).values, 1) == 21
        @test size(estimate_lp(Y_edge, 1, 5; lags=2, response_vars=[2]).B[1], 2) == 1
        @test eltype(estimate_lp(rand(rng, 1:10, 80, 2), 1, 5; lags=2).Y) == Float64
    end

    @testset "Confidence Interval & Cumulative IRF Properties" begin
        rng = Xoshiro(44444)
        Y_ci = dgp_var(rng; A=[0.5 0.0; 0.0 0.5], B0=Matrix{Float64}(I, 2, 2), T=200).Y
        model_ci = estimate_lp(Y_ci, 1, 10; lags=2, cov_type=:newey_west)
        irf_95 = irf(model_ci; conf_level=0.95)
        irf_90 = irf(model_ci; conf_level=0.90)
        irf_68 = irf(model_ci; conf_level=0.68)

        @test all(irf_95.ci_lower .<= irf_95.values .<= irf_95.ci_upper)
        @test all((irf_95.ci_upper .- irf_95.ci_lower) .>= 0)
        @test mean(irf_95.ci_upper - irf_95.ci_lower) >= mean(irf_90.ci_upper - irf_90.ci_lower)
        @test mean(irf_90.ci_upper - irf_90.ci_lower) >= mean(irf_68.ci_upper - irf_68.ci_lower)

        rng = Xoshiro(55555)
        Y_cum = dgp_var(rng; A=[0.5 0.0; 0.0 0.5], B0=Matrix{Float64}(I, 2, 2), T=150).Y
        irf_std = irf(estimate_lp(Y_cum, 1, 10; lags=2))
        irf_cum = cumulative_irf(irf_std)
        @test size(irf_cum.values) == size(irf_std.values)
        @test irf_cum.values[1, :] ≈ irf_std.values[1, :]
        @test irf_cum.values ≈ cumsum(irf_std.values, dims=1)
    end

    @testset "LPModel StatsAPI, Accessors & Predict" begin
        rng = Xoshiro(86868)
        T_acc, n_acc = 150, 3
        Y_acc = zeros(T_acc, n_acc)
        for t in 2:T_acc
            Y_acc[t, :] = 0.5 * Y_acc[t-1, :] + randn(rng, n_acc)
        end
        model = estimate_lp(Y_acc, 1, 10; lags=4)

        @test coef(model) == model.B && coef(model) isa Vector{<:Matrix}
        @test coef(model, 0) == model.B[1] && coef(model, 4) isa Matrix && coef(model, 5) == model.B[6]
        @test residuals(model) == model.residuals && residuals(model, 0) == model.residuals[1]
        @test vcov(model) == model.vcov && vcov(model, 0) == model.vcov[1]
        @test nobs(model) == T_acc && nobs(model, 0) == model.T_eff[1] && nobs(model, 0) > 0
        @test dof(model) == sum(length(b) for b in model.B) && dof(model) > 0
        @test islinear(model) == true
        @test MacroEconometricModels.nvars(model) == n_acc
        @test MacroEconometricModels.nlags(model) == 4
        @test MacroEconometricModels.nhorizons(model) == 11
        @test MacroEconometricModels.nresponse(model) == n_acc

        # Residual identity: predict + residuals ≈ Y_h
        preds = predict(model)
        @test length(preds) == 11
        for h in 0:10
            pred_h = predict(model, h)
            res_h = residuals(model, h)
            @test size(pred_h) == size(res_h)
            t_end = T_acc - h
            t_start = t_end - model.T_eff[h + 1] + 1
            Y_h = MacroEconometricModels.build_response_matrix(
                model.Y, h, t_start, t_end, model.response_vars)
            @test pred_h + res_h ≈ Y_h
        end
    end

    @testset "LP Gram rank-1 downdate (#210 box E)" begin
        rng = Xoshiro(4242)
        Tn, n = 220, 3
        Y = zeros(Tn, n)
        for t in 2:Tn
            Y[t, :] = 0.6 .* Y[t-1, :] .+ randn(rng, n)
        end
        horizon, lags = 12, 4
        model = estimate_lp(Y, 1, horizon; lags=lags, cov_type=:newey_west)

        maxrel_B, maxrel_V = 0.0, 0.0
        rel(a, b) = maximum(abs.(a .- b)) / max(1e-12, maximum(abs.(b)))
        for h in 0:horizon
            Y_h, X_h, _ = MacroEconometricModels.construct_lp_matrices(
                Y, 1, h, lags; response_vars=collect(1:n))
            XtX_inv_direct = MacroEconometricModels.robust_inv(X_h' * X_h)
            B_direct = XtX_inv_direct * (X_h' * Y_h)
            U_direct = Y_h - X_h * B_direct
            V_direct = MacroEconometricModels._lp_robust_vcov(X_h, U_direct, model.cov_estimator, h)
            maxrel_B = max(maxrel_B, rel(model.B[h + 1], B_direct))
            maxrel_V = max(maxrel_V, rel(model.vcov[h + 1], V_direct))
            @test isapprox(model.B[h + 1], B_direct; rtol=1e-10)
            @test isapprox(model.vcov[h + 1], V_direct; rtol=1e-10)
        end
        @test maxrel_B < 1e-10 && maxrel_V < 1e-10
    end

    @testset "LP bootstrap IRF bands (#370, T271)" begin
        rng = Random.Xoshiro(371)
        Y = dgp_var(rng; A=[0.6 0.1; 0.2 0.5], B0=Matrix{Float64}(I, 2, 2), T=300).Y
        m = estimate_lp(Y, 1, 8; lags=2)
        a = irf(m)

        @testset "bands change, point estimates do not" begin
            for sch in (:wild, :block, :iid)
                b = irf(m; ci_method=:bootstrap, bootstrap=sch, n_boot=200, seed=1)
                @test b.values == a.values && b.se == a.se
                @test all(isfinite, b.ci_lower) && all(isfinite, b.ci_upper)
                @test all(b.ci_lower .<= b.ci_upper)
                @test b.ci_lower != a.ci_lower
                @test size(b.ci_lower) == size(a.ci_lower)
            end
        end

        @testset "bands bracket the point estimate and roughly match analytical ones" begin
            b = irf(m; ci_method=:bootstrap, bootstrap=:wild, n_boot=500, seed=2)
            btol = 1e-9
            @test all(b.ci_lower .<= b.values .+ btol)
            @test all(b.values .<= b.ci_upper .+ btol)
            @test minimum(b.ci_upper .- b.ci_lower) < 1e-12
            @test mean(b.ci_upper .- b.ci_lower) ≈ mean(a.ci_upper .- a.ci_lower) rtol=0.35
        end

        @testset "reproducibility and validation" begin
            @test irf(m; ci_method=:bootstrap, n_boot=100, seed=7).ci_lower ==
                  irf(m; ci_method=:bootstrap, n_boot=100, seed=7).ci_lower
            @test_throws ArgumentError irf(m; ci_method=:bogus)
            @test_throws ArgumentError irf(m; ci_method=:bootstrap, bootstrap=:bogus, n_boot=10)
            c = irf(estimate_lp(Y, 1, 6; lags=2); ci_method=:bootstrap, bootstrap=:block, n_boot=100, seed=4)
            @test all(isfinite, c.ci_lower) && all(c.ci_lower .<= c.ci_upper)
            @test size(c.ci_lower, 1) == 7
        end
    end
end
