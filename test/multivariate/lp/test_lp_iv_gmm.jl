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

@testset "Local Projections — LP-IV & GMM" begin

    @testset "LP-IV (Stock & Watson 2018)" begin
        d = dgp_lp_iv(Xoshiro(94); T=300)
        Y, Z = d.Y, d.Z

        horizon = 5
        model = estimate_lp_iv(Y, 1, Z, horizon; lags=2)

        @test model isa LPIVModel
        @test length(model.first_stage_F) == horizon + 1
        @test all(model.first_stage_F .> 100)

        wk_test = test_weak_instruments(model; threshold=10.0)
        @test haskey(wk_test, :F_stats)
        @test haskey(wk_test, :passes_threshold)
        @test all(wk_test[:passes_threshold])

        result = irf(model)
        @test result isa LPImpulseResponse
        @test result.values[1, 2] ≈ 1.0 atol=0.2
    end

    @testset "LP-IV recovers θ·φʰ on the shared IV DGP" begin
        d = dgp_lp_iv(Xoshiro(21); T=2000)
        m = estimate_lp_iv(d.Y, 1, d.Z, 4; lags=2)
        r = irf(m)
        @test [r.values[h + 1, 2] for h in 0:2] ≈ [1.0 * 0.5^h for h in 0:2] atol=0.2
        @test 0.5 * 4495 < m.first_stage_F[1] < 2 * 4495
    end

    @testset "LP-IV HAC-robust F-statistic (#35)" begin
        rng = Xoshiro(35035)
        T_hac, n_hac = 400, 2

        Z_hac = randn(rng, T_hac, 1)
        shock_hac = 0.5 * Z_hac[:, 1] + 0.5 * randn(rng, T_hac)

        Y_hac = zeros(T_hac, n_hac)
        Y_hac[:, 1] = shock_hac
        for t in 2:T_hac
            Y_hac[t, 2] = 0.6 * Y_hac[t-1, 2] + 0.5 * shock_hac[t] + randn(rng)
        end

        horizon = 8
        model_hac = estimate_lp_iv(Y_hac, 1, Z_hac, horizon; lags=2)

        @test all(model_hac.first_stage_F .> 0)
        @test all(isfinite.(model_hac.first_stage_F))
        @test all(0.5 * 395 .< model_hac.first_stage_F .< 2 * 395)
        @test model_hac.first_stage_F[1] > 0

        endog_test = randn(rng, 100)
        Z_test = randn(rng, 100, 1)
        ctrl_test = randn(rng, 100, 3)
        fs0 = MacroEconometricModels.first_stage_regression(endog_test, Z_test, ctrl_test; h=0)
        fs5 = MacroEconometricModels.first_stage_regression(endog_test, Z_test, ctrl_test; h=5)
        @test fs0.F_stat > 0 && fs5.F_stat > 0
        @test isfinite(fs0.F_stat) && fs0.F_stat < 10
        @test isfinite(fs5.F_stat) && fs5.F_stat < 10
    end

    @testset "LP-IV Weak Instrument Handling" begin
        d = dgp_lp_iv(Xoshiro(66666); T=200, pi1=0.1)
        model_weak = estimate_lp_iv(d.Y, 1, d.Z, 5; lags=2)
        @test model_weak isa LPIVModel

        wk_test = test_weak_instruments(model_weak; threshold=10.0)
        @test haskey(wk_test, :F_stats)
        @test haskey(wk_test, :passes_threshold)

        maxFs = map(66666:66672) do s
            dd = dgp_lp_iv(Xoshiro(s); T=200, pi1=0.1)
            mm = estimate_lp_iv(dd.Y, 1, dd.Z, 5; lags=2)
            maximum(test_weak_instruments(mm; threshold=10.0)[:F_stats])
        end
        @test median(maxFs) < 10.0
    end

    @testset "LP-IV Sargan Overidentification Test" begin
        rng = Xoshiro(77777)
        T_sar, n_sar = 300, 2

        Z_sar = randn(rng, T_sar, 2)
        shock_sar = 0.4 * Z_sar[:, 1] + 0.3 * Z_sar[:, 2] + 0.3 * randn(rng, T_sar)

        Y_sar = zeros(T_sar, n_sar)
        Y_sar[:, 1] = shock_sar
        for t in 2:T_sar
            Y_sar[t, 2] = 0.3 * Y_sar[t-1, 2] + 0.5 * shock_sar[t] + randn(rng)
        end

        model_sar = estimate_lp_iv(Y_sar, 1, Z_sar, 5; lags=2)
        @test model_sar isa LPIVModel
        @test MacroEconometricModels.n_instruments(model_sar) == 2

        sargan_result = MacroEconometricModels.test_sargan(model_sar, 0)
        @test haskey(sargan_result, :J_stat)
        @test haskey(sargan_result, :p_value)
        @test haskey(sargan_result, :df)
        @test sargan_result.df == 1
        @test sargan_result.valid == true

        # Verify Frisch-Waugh textbook Sargan J over non-degenerate equations (#209 R-26)
        let h0 = 0
            U_h = model_sar.residuals[h0 + 1]
            T_h = model_sar.T_eff[h0 + 1]
            t0, t1 = MacroEconometricModels.compute_horizon_bounds(size(model_sar.Y, 1), h0, model_sar.lags)
            Zc = model_sar.instruments[t0:t1, :]
            nvar = size(model_sar.Y, 2)
            W = ones(size(Zc, 1), 1 + nvar * model_sar.lags)
            MacroEconometricModels.build_control_columns!(W, model_sar.Y, t0, t1, model_sar.lags, 2)
            Ztil = Zc .- W * (MacroEconometricModels.robust_inv(W' * W) * (W' * Zc))
            ZtZ_inv = MacroEconometricModels.robust_inv(Ztil' * Ztil)
            nresp = size(U_h, 2)
            s2 = [sum(U_h[:, eq] .^ 2) / T_h for eq in 1:nresp]
            keep = findall(s -> s > sqrt(eps(Float64)) * maximum(s2), s2)
            @test length(keep) == nresp - 1
            @test !(model_sar.shock_var in keep)
            J_textbook = sum(begin
                u = U_h[:, eq]; Zu = Ztil' * u
                (Zu' * ZtZ_inv * Zu) / s2[eq]
            end for eq in keep) / length(keep)
            @test sargan_result.J_stat ≈ J_textbook rtol=1e-8
            @test !isapprox(sargan_result.J_stat, T_h * J_textbook; rtol=1e-6)
        end

        # Just-identified model returns valid == false
        Z_just = randn(rng, T_sar, 1)
        shock_just = 0.5 * Z_just[:, 1] + 0.5 * randn(rng, T_sar)
        Y_just = zeros(T_sar, n_sar)
        Y_just[:, 1] = shock_just
        for t in 2:T_sar
            Y_just[t, 2] = 0.3 * Y_just[t-1, 2] + 0.5 * shock_just[t] + randn(rng)
        end
        model_just = estimate_lp_iv(Y_just, 1, Z_just, 3; lags=2)
        @test MacroEconometricModels.test_sargan(model_just, 0).valid == false
    end

    @testset "LP-IV Horizon-Aware Bandwidth" begin
        rng = Xoshiro(91002)
        T_ivh, n_ivh = 300, 2

        Z_ivh = randn(rng, T_ivh, 1)
        shock_ivh = 0.5 * Z_ivh[:, 1] + 0.5 * randn(rng, T_ivh)
        Y_ivh = zeros(T_ivh, n_ivh)
        Y_ivh[:, 1] = shock_ivh
        for t in 2:T_ivh
            Y_ivh[t, 2] = 0.6 * Y_ivh[t-1, 2] + 0.5 * shock_ivh[t] + randn(rng)
        end

        model_ivh = estimate_lp_iv(Y_ivh, 1, Z_ivh, 10; lags=2)
        irf_ivh = irf(model_ivh)
        @test all(irf_ivh.se .> 0) && all(isfinite.(irf_ivh.se))
        @test irf_ivh.se[6, 2] >= irf_ivh.se[2, 2] * 0.7
    end

    @testset "GMM Estimation" begin
        rng = Xoshiro(42)
        T_gmm = 200
        z = randn(rng, T_gmm)
        x = 0.7 .* z .+ 0.5 .* randn(rng, T_gmm)
        u = randn(rng, T_gmm)
        y = 1.5 .+ 2.0 .* x .+ u
        data = (y=y, x=x, z=z)

        function iv_moments(theta, data)
            res = data.y .- theta[1] .- theta[2] .* data.x
            hcat(res, data.z .* res)
        end

        model = estimate_gmm(iv_moments, [0.0, 0.0], data; weighting=:two_step)
        @test model isa GMMModel
        @test model.n_moments == 2
        @test model.n_params == 2
        @test model.converged
        @test isapprox(model.theta[1], 1.5, atol=0.5)
        @test isapprox(model.theta[2], 2.0, atol=0.5)

        j_result = test_hansen_j(model)
        @test j_result.df == 0

        summary = gmm_summary(model)
        @test haskey(summary, :theta) && haskey(summary, :se) && haskey(summary, :t_stats)
    end

    @testset "LPIVModel StatsAPI, Accessors & Predict" begin
        rng = Random.Xoshiro(7041)
        Y = randn(rng, 200, 3)
        Z = randn(rng, 200, 1)
        lpiv = MacroEconometricModels._suppress_warnings() do
            estimate_lp_iv(Y, 1, Z, 6; lags=2)
        end

        @test coef(lpiv) isa Vector{<:Matrix}
        @test coef(lpiv, 0) isa Matrix
        @test residuals(lpiv) isa Vector{<:Matrix}
        @test residuals(lpiv, 0) == lpiv.residuals[1]
        @test vcov(lpiv) isa Vector{<:Matrix}
        @test nobs(lpiv) == 200
        @test islinear(lpiv) == true

        # Predict + residuals identity & n_instruments accessor
        rng = Xoshiro(99001)
        T_pr, n_pr, horizon, lags = 200, 2, 5, 2
        Z2 = randn(rng, T_pr, 2)
        shock = 0.5 * Z2[:, 1] + 0.5 * randn(rng, T_pr)
        Y_iv = zeros(T_pr, n_pr)
        Y_iv[:, 1] = shock
        for t in 2:T_pr
            Y_iv[t, 2] = 0.3 * Y_iv[t-1, 2] + 0.5 * shock[t] + randn(rng)
        end
        model = estimate_lp_iv(Y_iv, 1, Z2, horizon; lags=lags)
        @test MacroEconometricModels.n_instruments(model) == 2

        preds = predict(model)
        @test length(preds) == horizon + 1
        for h in 0:horizon
            pred_h = predict(model, h)
            res_h = residuals(model, h)
            t_end = T_pr - h
            t_start = t_end - model.T_eff[h + 1] + 1
            Y_h = MacroEconometricModels.build_response_matrix(
                model.Y, h, t_start, t_end, model.response_vars)
            @test pred_h + res_h ≈ Y_h
        end
    end
end
