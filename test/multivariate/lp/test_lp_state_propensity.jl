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

@testset "Local Projections — State-Dependent & Propensity LP" begin

    @testset "State-Dependent LP (Auerbach & Gorodnichenko 2013)" begin
        rng = Xoshiro(42)
        T, n = 300, 2
        z = cumsum(randn(rng, T)) ./ sqrt(T)
        z_standardized = (z .- mean(z)) ./ std(z)

        Y = zeros(T, n)
        for t in 2:T
            F_t = 1 / (1 + exp(-1.5 * z_standardized[t]))
            rho_t = F_t * 0.8 + (1 - F_t) * 0.3
            Y[t, :] = rho_t * Y[t-1, :] + randn(rng, n)
        end

        horizon = 8
        model = estimate_state_lp(Y, 1, z_standardized, horizon;
                                   gamma=1.5, threshold=0.0, lags=2)

        @test model isa StateLPModel
        @test length(model.B_expansion) == horizon + 1
        @test length(model.B_recession) == horizon + 1
        @test model.state.gamma == 1.5
        @test all(0 .<= model.state.F_values .<= 1)

        irf_result = irf(model; regime=:both)
        @test haskey(irf_result, :expansion)
        @test haskey(irf_result, :recession)
        @test haskey(irf_result, :difference)

        diff_test = test_regime_difference(model; h=0)
        @test haskey(diff_test, :t_stats)
        @test haskey(diff_test, :p_values)
    end

    @testset "State LP regime IRFs + difference power/size on hard-threshold DGP" begin
        nrej_size = map(31:35) do s
            d = dgp_state_dependent_var(Xoshiro(s); T=1200)
            m = estimate_state_lp(d.Y, 1, d.z, 6; gamma=10.0, threshold=0.0, lags=2)
            r = irf(m; regime=:both)
            @test all(r[:expansion].values[2:4, 1] .> r[:recession].values[2:4, 1])
            dt = test_regime_difference(m)
            @test all(dt[:p_values][2:3, 1] .< 0.05)
            count(dt[:p_values][:, 2] .< 0.05)
        end
        @test sum(nrej_size) / length(nrej_size) < 1.0
    end

    @testset "Transition Functions for State-Dependent LP" begin
        rng = Xoshiro(10101)
        z = randn(rng, 100)
        gamma, c = 1.5, 0.0

        # Logistic transition: increasing in z (high z -> expansion F -> 1)
        F_logistic = MacroEconometricModels.logistic_transition(z, gamma, c)
        @test all(0 .<= F_logistic .<= 1)
        @test MacroEconometricModels.logistic_transition(c, gamma, c) ≈ 0.5
        @test MacroEconometricModels.logistic_transition([10.0], gamma, c)[1] > 0.99
        @test MacroEconometricModels.logistic_transition([-10.0], gamma, c)[1] < 0.01
        @test MacroEconometricModels.logistic_transition(5.0, gamma, c) >
              MacroEconometricModels.logistic_transition(-5.0, gamma, c)
        @test issorted(MacroEconometricModels.logistic_transition(sort(z), gamma, c))

        # Exponential transition
        F_exp = MacroEconometricModels.exponential_transition(z, gamma, c)
        @test all(0 .<= F_exp .<= 1)
        @test MacroEconometricModels.exponential_transition([c], gamma, c)[1] ≈ 0.0

        # Indicator transition
        F_ind = MacroEconometricModels.indicator_transition(z, c)
        @test all(F_ind .== 0.0 .|| F_ind .== 1.0)
        @test sum(F_ind) == sum(z .>= c)
    end

    @testset "State-Dependent LP — regime label orientation (T101 #200)" begin
        rng = Xoshiro(9090)
        T_lab = 400
        z_lab = zeros(T_lab)
        for t in 2:T_lab
            z_lab[t] = 0.9 * z_lab[t-1] + randn(rng)
        end
        Y_lab = zeros(T_lab, 1)
        for t in 2:T_lab
            F = 1 / (1 + exp(-3.0 * z_lab[t-1]))
            rho = F * 0.8 + (1 - F) * 0.1
            Y_lab[t, 1] = rho * Y_lab[t-1, 1] + randn(rng)
        end
        m_lab = estimate_state_lp(Y_lab, 1, z_lab, 6; gamma=3.0, threshold=0.0, lags=1)
        @test sum(irf(m_lab; regime=:expansion).values) > sum(irf(m_lab; regime=:recession).values)
    end

    @testset "State Transition Parameter Estimation" begin
        rng = Xoshiro(20202)
        T_st, n_st = 200, 2
        z_st = randn(rng, T_st)
        Y_st = zeros(T_st, n_st)
        for t in 2:T_st
            Y_st[t, :] = 0.5 * Y_st[t-1, :] + randn(rng, n_st)
        end

        result_nlls = MacroEconometricModels.estimate_transition_params(
            Y_st, 1, z_st; method=:nlls, c_init=:median)
        @test haskey(result_nlls, :gamma) && haskey(result_nlls, :c) && haskey(result_nlls, :F_values)
        @test result_nlls.gamma > 0
        @test all(0 .<= result_nlls.F_values .<= 1)
        @test result_nlls.convergence_info.method == :nlls

        result_grid = MacroEconometricModels.estimate_transition_params(
            Y_st, 1, z_st; method=:grid_search, c_init=:mean)
        @test haskey(result_grid, :gamma) && haskey(result_grid, :c)
        @test result_grid.convergence_info.method == :grid_search

        F_nlls = MacroEconometricModels.logistic_transition(z_st, result_nlls.gamma, result_nlls.c)
        F_grid = MacroEconometricModels.logistic_transition(z_st, result_grid.gamma, result_grid.c)
        @test all(0 .<= F_nlls .<= 1) && all(0 .<= F_grid .<= 1)
    end

    @testset "State Transition Parameter Estimation — data-driven (T091 #190)" begin
        rng = Xoshiro(4243)
        T_dd = 200
        z_dd = zeros(T_dd)
        for t in 2:T_dd
            z_dd[t] = 0.9 * z_dd[t-1] + randn(rng)
        end
        Y_dd = zeros(T_dd, 2)
        for t in 2:T_dd
            F_t = 1 / (1 + exp(-2.5 * z_dd[t-1]))
            rho = F_t * 0.8 + (1 - F_t) * 0.2
            Y_dd[t, :] = rho * Y_dd[t-1, :] + randn(rng, 2)
        end

        # (i) Objective varies meaningfully with γ
        ssr_lo = MacroEconometricModels._state_lp_transition_ssr(z_dd, Y_dd, 1, 1.0, 0.0; lags=2)
        ssr_hi = MacroEconometricModels._state_lp_transition_ssr(z_dd, Y_dd, 1, 5.0, 0.0; lags=2)
        @test isfinite(ssr_lo) && isfinite(ssr_hi) && ssr_lo >= 0 && ssr_hi >= 0
        @test abs(ssr_lo - ssr_hi) > 1e-3 * abs(ssr_lo)

        # (ii) :grid_search minimizes that objective over its internal grid
        res_grid_dd = MacroEconometricModels.estimate_transition_params(
            Y_dd, 1, z_dd; method=:grid_search, lags=2)
        gamma_grid = collect(range(0.5, 5.0, length=20))
        c_grid = quantile(z_dd, range(0.1, 0.9, length=20))
        best_ssr, best_gamma = Inf, NaN
        for g in gamma_grid, c in c_grid
            s = MacroEconometricModels._state_lp_transition_ssr(z_dd, Y_dd, 1, g, c; lags=2)
            s < best_ssr && ((best_ssr, best_gamma) = (s, g))
        end
        @test res_grid_dd.gamma == best_gamma

        # (iii) :nlls moves away from gamma_init and matches or beats the grid
        res_nlls_dd = MacroEconometricModels.estimate_transition_params(
            Y_dd, 1, z_dd; method=:nlls, gamma_init=1.5, lags=2)
        @test res_nlls_dd.gamma != 1.5
        ssr_nlls_dd = MacroEconometricModels._state_lp_transition_ssr(
            z_dd, Y_dd, 1, res_nlls_dd.gamma, res_nlls_dd.c; lags=2)
        @test ssr_nlls_dd <= best_ssr + 1e-6

        # Univariate n == 1 is unidentified for (γ, c)
        Y_uni = reshape(Y_dd[:, 1], :, 1)
        @test_throws ArgumentError MacroEconometricModels.estimate_transition_params(
            Y_uni, 1, z_dd; method=:nlls, lags=2)
        @test_throws ArgumentError estimate_state_lp(Y_uni, 1, z_dd, 4)
    end

    @testset "State-Dependent LP — predetermined transition weight (T100 #199)" begin
        rng = Xoshiro(5150)
        T_pd, n_pd = 150, 2
        z_pd = randn(rng, T_pd)
        Y_pd = zeros(T_pd, n_pd)
        for t in 2:T_pd
            Y_pd[t, :] = 0.4 * Y_pd[t-1, :] + randn(rng, n_pd)
        end
        gamma_pd, c_pd, lags_pd = 2.0, 0.0, 2
        m_pd = estimate_state_lp(Y_pd, 1, z_pd, 0; gamma=gamma_pd, threshold=c_pd, lags=lags_pd)

        F = MacroEconometricModels.logistic_transition(z_pd, gamma_pd, c_pd)
        n, lags = n_pd, lags_pd
        t_start, t_end = max(lags + 1, 2), T_pd
        kpr = 2 + n * lags
        ktot = 2 * kpr
        T_h = t_end - t_start + 1
        build(weight) = begin
            X = zeros(T_h, ktot); Ym = zeros(T_h, n)
            for (i, t) in enumerate(t_start:t_end)
                Ft = weight == :pre ? F[t-1] : F[t]
                X[i, 1] = Ft; X[i, 2] = Ft * Y_pd[t, 1]; col = 3
                for lag in 1:lags, var in 1:n
                    X[i, col] = Ft * Y_pd[t-lag, var]; col += 1
                end
                X[i, kpr+1] = 1 - Ft; X[i, kpr+2] = (1 - Ft) * Y_pd[t, 1]; col = kpr + 3
                for lag in 1:lags, var in 1:n
                    X[i, col] = (1 - Ft) * Y_pd[t-lag, var]; col += 1
                end
                Ym[i, :] = Y_pd[t, :]
            end
            MacroEconometricModels.robust_inv(X'X) * (X'Ym)
        end
        B_pre = build(:pre)
        @test m_pd.B_expansion[1] ≈ B_pre[1:kpr, :] atol=1e-8
        @test m_pd.B_recession[1] ≈ B_pre[kpr+1:end, :] atol=1e-8
        B_con = build(:con)
        @test !isapprox(m_pd.B_expansion[1], B_con[1:kpr, :]; atol=1e-6)

        # lags=0 guard bumps t_start to 2 so F[t-1] stays in bounds
        rng = Xoshiro(313)
        T_l0 = 60
        z_l0 = randn(rng, T_l0)
        Y_l0 = zeros(T_l0, 2)
        for t in 2:T_l0
            Y_l0[t, :] = 0.5 * Y_l0[t-1, :] + randn(rng, 2)
        end
        m0 = estimate_state_lp(Y_l0, 1, z_l0, 3; gamma=1.5, threshold=0.0, lags=0)
        for h in 0:3
            @test m0.T_eff[h+1] == T_l0 - 1 - h
        end
    end

    @testset "State-Dependent LP — Regime IRFs & Horizon-Aware Bandwidth" begin
        rng = Xoshiro(30303)
        T_reg, n_reg = 250, 2
        z_reg = cumsum(randn(rng, T_reg)) ./ sqrt(T_reg)
        z_std = (z_reg .- mean(z_reg)) ./ std(z_reg)
        Y_reg = zeros(T_reg, n_reg)
        for t in 2:T_reg
            F_t = 1 / (1 + exp(-1.5 * z_std[t]))
            rho_t = F_t * 0.8 + (1 - F_t) * 0.3
            Y_reg[t, :] = rho_t * Y_reg[t-1, :] + randn(rng, n_reg)
        end
        model_reg = estimate_state_lp(Y_reg, 1, z_std, 8; gamma=1.5, threshold=0.0, lags=2)

        for regime in [:expansion, :recession, :difference]
            irf_r = irf(model_reg; regime=regime)
            @test irf_r isa NamedTuple && haskey(irf_r, :values) && irf_r.regime == regime
        end
        irf_both = irf(model_reg; regime=:both)
        @test irf_both isa NamedTuple && haskey(irf_both, :expansion) &&
              haskey(irf_both, :recession) && haskey(irf_both, :difference)

        diff_all = test_regime_difference(model_reg)
        @test diff_all isa NamedTuple && haskey(diff_all, :t_stats) &&
              haskey(diff_all, :p_values) && haskey(diff_all, :joint_test)
        @test size(diff_all.t_stats, 1) == 9

        # Explicit gamma & horizon-aware bandwidth
        rng = Xoshiro(91003)
        state_slh = randn(rng, 250)
        Y_slh = dgp_var(rng; A=[0.6 0.0; 0.0 0.6], B0=Matrix{Float64}(I, 2, 2), T=250).Y
        model_slh = estimate_state_lp(Y_slh, 1, state_slh, 8; lags=2, gamma=2.0)
        @test model_slh isa StateLPModel
        irf_slh = irf(model_slh; regime=:expansion)
        @test all(irf_slh.se .> 0) && all(isfinite.(irf_slh.se))
        @test irf_slh.se[end, 1] >= irf_slh.se[1, 1] * 0.3
    end

    @testset "Propensity Score LP (Angrist et al. 2018)" begin
        rng = Xoshiro(289)
        T, n = 300, 2
        X = randn(rng, T, 2)
        propensity_true = 1 ./ (1 .+ exp.(-0.5 .* X[:, 1] .- 0.3 .* X[:, 2]))
        treatment = rand(rng, T) .< propensity_true

        Y0 = zeros(T, n)
        Y1 = zeros(T, n)
        for t in 2:T
            Y0[t, :] = 0.5 * Y0[t-1, :] .+ 0.8 .* X[t, 1] .+ randn(rng, n)
            Y1[t, :] = Y0[t, :] .+ 0.5
        end
        Y = similar(Y0)
        for t in 1:T
            Y[t, :] = treatment[t] ? Y1[t, :] : Y0[t, :]
        end

        horizon = 5
        model = estimate_propensity_lp(Y, treatment, X, horizon; ps_method=:logit, lags=2)
        @test model isa PropensityLPModel
        @test all(0 .< model.propensity_scores .< 1)
        @test size(model.ate) == (horizon + 1, n)
        @test MacroEconometricModels.n_treated(model) == sum(treatment)
        @test MacroEconometricModels.n_control(model) == sum(.!treatment)

        @test model.ate[1, 1] ≈ 0.5 atol=0.2
        naive_gap = mean(Y[treatment .== 1, 1]) - mean(Y[treatment .== 0, 1])
        @test naive_gap - 0.5 > 0.15
        ps_hat = estimate_propensity_score(Vector{Bool}(treatment), X; method=:logit)
        @test cor(ps_hat, propensity_true) > 0.9

        diag = propensity_diagnostics(model)
        @test diag isa NamedTuple && haskey(diag, :propensity_summary) &&
              haskey(diag, :overlap) && haskey(diag, :balance)
        @test irf(model) isa LPImpulseResponse

        dr_model = estimate_doubly_robust_lp(Y, treatment, X, horizon; lags=2)
        @test dr_model isa PropensityLPModel
        @test dr_model.ate[1, 1] ≈ 0.5 atol=0.2
    end

    @testset "Propensity Score Methods & Inverse Propensity Weights" begin
        rng = Xoshiro(40404)
        T_ps = 200
        X_ps = randn(rng, T_ps, 2)
        p_true = 1 ./ (1 .+ exp.(-0.5 .* X_ps[:, 1] .- 0.3 .* X_ps[:, 2]))
        treatment_ps = rand(rng, T_ps) .< p_true

        p_logit = MacroEconometricModels.estimate_propensity_score(treatment_ps, X_ps; method=:logit)
        @test all(0 .< p_logit .< 1) && length(p_logit) == T_ps
        p_probit = MacroEconometricModels.estimate_propensity_score(treatment_ps, X_ps; method=:probit)
        @test all(0 .< p_probit .< 1)
        p_int = MacroEconometricModels.estimate_propensity_score(Int.(treatment_ps), X_ps; method=:logit)
        @test all(0 .< p_int .< 1)

        rng = Xoshiro(50505)
        n_ipw = 100
        treatment_ipw = rand(rng, Bool, n_ipw)
        propensity_ipw = 0.3 .+ 0.4 .* rand(rng, n_ipw)

        w_norm = MacroEconometricModels.inverse_propensity_weights(
            treatment_ipw, propensity_ipw; trimming=(0.05, 0.95), normalize=true)
        @test all(w_norm .> 0) && length(w_norm) == n_ipw
        w_unnorm = MacroEconometricModels.inverse_propensity_weights(
            treatment_ipw, propensity_ipw; trimming=(0.01, 0.99), normalize=false)
        @test all(w_unnorm .> 0)

        propensity_extreme = vcat(fill(0.001, 10), fill(0.5, 80), fill(0.999, 10))
        w_trimmed = MacroEconometricModels.inverse_propensity_weights(
            rand(rng, Bool, 100), propensity_extreme; trimming=(0.05, 0.95), normalize=false)
        @test maximum(w_trimmed) < 100
    end

    @testset "Doubly-robust LP HAC SEs & IPW vs DR comparison (T102 #201)" begin
        rng = Random.Xoshiro(77)
        T_p, H_p = 400, 6
        Xp = randn(rng, T_p, 2)
        latent = 0.4 .* Xp[:, 1] .+ 0.3 .* Xp[:, 2]
        Dp = rand(rng, T_p) .< (1.0 ./ (1.0 .+ exp.(-latent)))
        Yp = zeros(T_p, 1)
        for t in 2:T_p
            Yp[t, 1] = 0.8 * Yp[t-1, 1] + 0.5 * Xp[t, 1] + Dp[t] * 1.0 + randn(rng)
        end
        m_nw = estimate_doubly_robust_lp(Yp, Dp, Xp, H_p; lags=2, cov_type=:newey_west)
        m_wh = estimate_doubly_robust_lp(Yp, Dp, Xp, H_p; lags=2, cov_type=:white)
        @test all(isfinite, m_nw.ate_se) && all(m_nw.ate_se .>= 0)
        reldiff = maximum(abs.(m_nw.ate_se[:, 1] .- m_wh.ate_se[:, 1]) ./ (m_wh.ate_se[:, 1] .+ eps()))
        @test reldiff > 0.03

        # Nonlinear confounding: IPW vs DR produce distinct ATEs and SEs
        rng = Random.Xoshiro(2024)
        T_dr, n_dr = 500, 2
        X_dr = randn(rng, T_dr, 2)
        latent_dr = 0.3 .* X_dr[:, 1] .+ 0.2 .* X_dr[:, 2] .+
                    0.8 .* X_dr[:, 1] .* X_dr[:, 2] .+ 0.4 .* X_dr[:, 1].^2
        D_dr = rand(rng, T_dr) .< (1.0 ./ (1.0 .+ exp.(-latent_dr)))
        Y_dr = zeros(T_dr, n_dr)
        for t in 2:T_dr
            Y_dr[t, :] = 0.3 .* Y_dr[t-1, :] .+ 1.5 .* X_dr[t, 1] .+ 0.8 .* X_dr[t, 2] .+
                         0.5 .* X_dr[t, 1] .* X_dr[t, 2] .+ D_dr[t] * 1.0 .+ 0.5 .* randn(rng, n_dr)
        end

        ipw_model = estimate_propensity_lp(Y_dr, D_dr, X_dr, 4; lags=2)
        dr_model = estimate_doubly_robust_lp(Y_dr, D_dr, X_dr, 4; lags=2)
        @test ipw_model isa PropensityLPModel && dr_model isa PropensityLPModel
        @test all(isfinite.(ipw_model.ate)) && all(isfinite.(dr_model.ate))
        @test maximum(abs, ipw_model.ate[1, :] .- 1.0) < 0.5
        @test maximum(abs, dr_model.ate[1, :] .- 1.0) < 0.5
        @test all(abs.(ipw_model.ate[2:end, :]) .< 0.5)
        @test all(abs.(dr_model.ate[2:end, :]) .< 0.5)
        @test ipw_model.ate != dr_model.ate
        @test ipw_model.ate_se != dr_model.ate_se
        @test ipw_model.ate[1, 1] > 0 && dr_model.ate[1, 1] > 0
    end

    @testset "StateLPModel & PropensityLPModel StatsAPI & Predict" begin
        rng = Random.Xoshiro(7043)
        Y_st = randn(rng, 200, 3)
        sv = randn(rng, 200)
        stlp = MacroEconometricModels._suppress_warnings() do
            estimate_state_lp(Y_st, 1, sv, 6; lags=2)
        end
        @test residuals(stlp) isa Vector{<:Matrix} && residuals(stlp, 0) isa Matrix
        @test nobs(stlp) == 200 && islinear(stlp) == true

        rng = Random.Xoshiro(7044)
        n = 200
        Y_pl = randn(rng, n, 3)
        tr_pl = rand(rng, Bool, n)
        cov_pl = randn(rng, n, 2)
        plp = MacroEconometricModels._suppress_warnings() do
            estimate_propensity_lp(Y_pl, tr_pl, cov_pl, 4)
        end
        @test coef(plp) isa Vector{<:Matrix}
        @test residuals(plp) isa Vector{<:Matrix} && residuals(plp, 0) == plp.residuals[1]
        @test vcov(plp) isa Vector{<:Matrix}
        @test nobs(plp) == n && islinear(plp) == true

        # Predict + residuals identity for both models
        rng = Xoshiro(99001)
        T_pr, n_pr, horizon, lags = 200, 2, 5, 2
        Y_pr = zeros(T_pr, n_pr)
        for t in 2:T_pr
            Y_pr[t, :] = 0.5 * Y_pr[t-1, :] + randn(rng, n_pr)
        end

        m_st = estimate_state_lp(Y_pr, 1, randn(rng, T_pr), horizon; lags=lags, gamma=1.5)
        @test residuals(m_st) == m_st.residuals && residuals(m_st, 0) == m_st.residuals[1]
        @test length(predict(m_st)) == horizon + 1
        for h in 0:horizon
            t_end = T_pr - h
            t_start = t_end - m_st.T_eff[h + 1] + 1
            Y_h = MacroEconometricModels.build_response_matrix(
                m_st.Y, h, t_start, t_end, m_st.response_vars)
            @test predict(m_st, h) + residuals(m_st, h) ≈ Y_h
        end

        m_pr = estimate_propensity_lp(Y_pr, randn(rng, T_pr) .> 0, randn(rng, T_pr, 2), horizon; lags=lags)
        @test residuals(m_pr, 0) == m_pr.residuals[1]
        @test length(predict(m_pr)) == horizon + 1
        for h in 0:horizon
            t_end = T_pr - h
            t_start = t_end - m_pr.T_eff[h + 1] + 1
            Y_h = MacroEconometricModels.build_response_matrix(
                m_pr.Y, h, t_start, t_end, m_pr.response_vars)
            @test predict(m_pr, h) + residuals(m_pr, h) ≈ Y_h
        end
    end
end
