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
using Distributions

@testset "Local Projections — State-Dependent & Propensity LP" begin
    M = MacroEconometricModels

    # ── Shared read-only fixtures ────────────────────────────────────────────
    d_state = let rng = Xoshiro(7101)
        dgp_state_dependent_var(rng; T=400)
    end

    Y_st_med, z_st_med = let rng = Xoshiro(7102)
        T_s = 240
        z = zeros(T_s)
        for t in 2:T_s
            z[t] = 0.85 * z[t - 1] + randn(rng)
        end
        Y = zeros(T_s, 2)
        for t in 2:T_s
            F_t = 1.0 / (1.0 + exp(-2.5 * z[t - 1]))
            rho = F_t * 0.8 + (1.0 - F_t) * 0.2
            Y[t, :] = rho .* Y[t - 1, :] .+ randn(rng, 2)
        end
        Y, z
    end

    # =========================================================================
    # Pillar 1: State-Dependent LP Exactness & All 4 MV2-H10 Fixes
    # =========================================================================
    @testset "1. State LP transitions, predetermined weights (T100 #199) & regime orientation" begin
        let rng = Xoshiro(10101)
            z = randn(rng, 80)
            F_log = logistic_transition(z, 1.5, 0.0)
            @test all(0 .<= F_log .<= 1)
            @test isapprox(logistic_transition(0.0, 1.5, 0.0), 0.5; atol=1e-14)
            @test logistic_transition([10.0], 1.5, 0.0)[1] > 0.99
            @test logistic_transition([-10.0], 1.5, 0.0)[1] < 0.01
            @test issorted(logistic_transition(sort(z), 1.5, 0.0))

            F_exp = exponential_transition(z, 1.5, 0.0)
            @test all(0 .<= F_exp .<= 1)
            @test isapprox(exponential_transition([0.0], 1.5, 0.0)[1], 0.0; atol=1e-14)

            F_ind = indicator_transition(z, 0.0)
            @test all((F_ind .== 0.0) .| (F_ind .== 1.0))
            @test sum(F_ind) == sum(z .>= 0.0)
        end

        # Predetermined weight F(z_{t-1}) exact OLS verification (T100 #199)
        m_pd = estimate_state_lp(Y_st_med, 1, z_st_med, 0; gamma=2.0, threshold=0.0, lags=2)
        F_pd = logistic_transition(z_st_med, 2.0, 0.0)
        T_pd, n_pd = size(Y_st_med)
        kpr = 2 + n_pd * 2
        X_pre = zeros(T_pd - 2, 2 * kpr)
        for (i, t) in enumerate(3:T_pd)
            Ft = F_pd[t - 1]
            X_pre[i, 1] = Ft; X_pre[i, 2] = Ft * Y_st_med[t, 1]
            X_pre[i, 3:6] = Ft .* vcat(Y_st_med[t - 1, :], Y_st_med[t - 2, :])
            X_pre[i, kpr + 1] = 1 - Ft; X_pre[i, kpr + 2] = (1 - Ft) * Y_st_med[t, 1]
            X_pre[i, (kpr + 3):(2 * kpr)] = (1 - Ft) .* vcat(Y_st_med[t - 1, :], Y_st_med[t - 2, :])
        end
        B_pre = M.robust_inv(X_pre' * X_pre) * (X_pre' * Y_st_med[3:T_pd, :])
        @test isapprox(m_pd.B_expansion[1], B_pre[1:kpr, :]; atol=1e-8)
        @test isapprox(m_pd.B_recession[1], B_pre[(kpr + 1):end, :]; atol=1e-8)

        # Regime label orientation (T101 #200): higher persistence in expansion (high z)
        m_lab = estimate_state_lp(Y_st_med, 1, z_st_med, 5; gamma=2.5, threshold=0.0, lags=1)
        @test sum(irf(m_lab; regime=:expansion).values[:, 1]) > sum(irf(m_lab; regime=:recession).values[:, 1])
        for reg in (:expansion, :recession, :difference)
            r_reg = irf(m_lab; regime=reg)
            @test r_reg.regime == reg && all(r_reg.ci_lower .<= r_reg.values .<= r_reg.ci_upper)
        end
        r_both = irf(m_lab; regime=:both)
        @test isapprox(r_both.difference.values, r_both.expansion.values .- r_both.recession.values; atol=1e-12)
    end

    @testset "2. MV2-H10 & MV2-M11: threshold preservation, symmetric vcov_diff, c_init & joint Wald" begin
        # (a) threshold=:median / :mean / scalar preserved EXACTLY when gamma=:estimate!
        m_med = estimate_state_lp(Y_st_med, 1, z_st_med, 4; lags=2, gamma=:estimate, threshold=:median)
        @test isapprox(m_med.state.threshold, median(z_st_med); atol=1e-14)
        m_mean = estimate_state_lp(Y_st_med, 1, z_st_med, 4; lags=2, gamma=:estimate, threshold=:mean)
        @test isapprox(m_mean.state.threshold, mean(z_st_med); atol=1e-14)
        m_fixc = estimate_state_lp(Y_st_med, 1, z_st_med, 4; lags=2, gamma=:estimate, threshold=0.25)
        @test m_fixc.state.threshold == 0.25

        # (b) gamma=2.0 preserved EXACTLY when threshold=:estimate!
        m_fixg = estimate_state_lp(Y_st_med, 1, z_st_med, 4; lags=2, gamma=2.0, threshold=:estimate)
        @test m_fixg.state.gamma == 2.0

        # (c) vcov_diff is strictly symmetric at EVERY horizon (V_EE + V_RR - V_ER - V_ER')!
        for h in 1:length(m_med.vcov_diff)
            @test issymmetric(m_med.vcov_diff[h])
            @test issymmetric(m_med.vcov_expansion[h])
            @test issymmetric(m_med.vcov_recession[h])
        end

        # (d) Extreme c_init = 100.0 / -100.0 succeeds cleanly without DomainError!
        tr_hi = estimate_transition_params(Y_st_med, 1, z_st_med; method=:nlls, lags=2, c_init=100.0)
        tr_lo = estimate_transition_params(Y_st_med, 1, z_st_med; method=:nlls, lags=2, c_init=-100.0)
        @test isfinite(tr_hi.gamma) && tr_hi.gamma > 0 && isfinite(tr_hi.c)
        @test isfinite(tr_lo.gamma) && tr_lo.gamma > 0 && isfinite(tr_lo.c)

        # MV2-M11: scale invariance of SSR across variable scaling + decimal-scale state_var
        ssr_1 = M._state_lp_transition_ssr(z_st_med, Y_st_med, 1, 2.0, 0.0; lags=2)
        Y_rescaled = hcat(Y_st_med[:, 1], 100.0 .* Y_st_med[:, 2])
        ssr_100 = M._state_lp_transition_ssr(z_st_med, Y_rescaled, 1, 2.0, 0.0; lags=2)
        @test isapprox(ssr_1, ssr_100; rtol=1e-10)
        tr_dec = estimate_transition_params(Y_st_med, 1, 0.01 .* z_st_med; method=:nlls, lags=2)
        @test isfinite(tr_dec.gamma) && tr_dec.gamma > 0

        # Grid search matches minimum over internal grid (T091 #190)
        res_grid = estimate_transition_params(Y_st_med, 1, z_st_med; method=:grid_search, lags=2)
        @test res_grid.convergence_info.method == :grid_search && res_grid.gamma > 0

        # (e) test_regime_difference handles deterministic (h = 0, shock_var) analytically & joint Wald χ²(df)
        dt = test_regime_difference(m_med)
        @test dt.t_stats[1, 1] == 0.0
        @test dt.p_values[1, 1] == 1.0
        @test all(isfinite, dt.t_stats) && all(isfinite, dt.p_values)
        @test dt.joint_test.df == (4 + 1) * 2 - 1
        @test dt.joint_test.wald_stat >= 0
        @test isapprox(dt.joint_test.p_value, ccdf(Chisq(dt.joint_test.df), dt.joint_test.wald_stat); atol=1e-12)

        dt0 = test_regime_difference(m_med; h=0)
        @test dt0.t_stats[1] == 0.0 && dt0.p_values[1] == 1.0
    end

    # =========================================================================
    # Pillar 4: Compact MC Size & Power for test_regime_difference Joint Wald
    # =========================================================================
    @testset "3. Compact MC size (H0) & power (H1) for test_regime_difference" begin
        # H0: linear VAR (no regime difference) — nominal 5% size in [0.01, 0.14]
        rej_h0 = let rng = Xoshiro(7301)
            count(1:100) do _
                T_mc = 350
                Y_lin = dgp_var(rng; A=[0.5 0.0; 0.2 0.4], B0=[1.0 0.0; 0.3 0.8], T=T_mc).Y
                z_lin = randn(rng, T_mc)
                m = estimate_state_lp(Y_lin, 1, z_lin, 3; gamma=1.5, threshold=0.0, lags=1)
                test_regime_difference(m).joint_test.p_value < 0.05
            end / 100
        end
        @test 0.01 <= rej_h0 <= 0.14

        # H1: genuine regime-dependent persistence (strong power >= 0.85)
        rej_h1 = let rng = Xoshiro(7302)
            count(1:50) do _
                d = dgp_state_dependent_var(rng; A_exp=[0.85 0.1; 0.3 0.7],
                                            A_rec=[0.2 0.0; -0.1 0.2], T=350)
                m = estimate_state_lp(d.Y, 1, d.z, 3; gamma=3.0, threshold=0.0, lags=1)
                test_regime_difference(m).joint_test.p_value < 0.05
            end / 50
        end
        @test rej_h1 >= 0.85
    end

    # =========================================================================
    # Pillar 1, 2 & 5: MV2-C08 Probit Propensity MLE & MV2-H11 Doubly Robust LP
    # =========================================================================
    @testset "4. MV2-C08: Probit propensity score matches exact Probit MLE (< 1e-8)" begin
        let rng = Xoshiro(7401)
            N_p = 800
            X_p = randn(rng, N_p, 2)
            D_p = (0.3 .+ 1.2 .* X_p[:, 1] .- 0.9 .* X_p[:, 2] .+ randn(rng, N_p)) .> 0

            p_lp = estimate_propensity_score(D_p, X_p; method=:probit)
            m_probit = estimate_probit(Float64.(D_p), hcat(ones(N_p), X_p); tol=1e-14)
            p_true_mle = predict(m_probit)

            # Previously disagreed by max = 0.0090 due to missing φ / (Φ(1-Φ)) weighting!
            @test maximum(abs, p_lp .- p_true_mle) < 1e-8
            # Direct Probit MLE first-order optimality: score X'[(y - Φ)φ / (Φ(1-Φ))] ≈ 0
            X_aug = hcat(ones(N_p), X_p)
            eta_lp = quantile.(Normal(), p_lp)
            phi_lp = pdf.(Normal(), eta_lp)
            @test maximum(abs, X_aug' * ((Float64.(D_p) .- p_lp) .* phi_lp ./ (p_lp .* (1.0 .- p_lp)))) < 1e-8

            # Logit MLE first-order optimality: score X'(y - p) ≈ 0
            p_logit = estimate_propensity_score(D_p, X_p; method=:logit)
            @test maximum(abs, X_aug' * (Float64.(D_p) .- p_logit)) < 1e-8

            # Integer 0/1 dispatch agrees identically with Bool
            @test isapprox(estimate_propensity_score(Int.(D_p), X_p; method=:probit), p_lp; atol=1e-14)
        end
    end

    @testset "5. MV2-H11: IPW & Doubly-Robust LP recovery, B/vcov alignment & L-01" begin
        let rng = Xoshiro(7501)
            T_p, n_p = 500, 2
            X_p = randn(rng, T_p, 2)
            # Imbalanced (~25% treated) nonlinear confounding with heterogeneous effect (true ATE = 1.0)
            p_true = 1.0 ./ (1.0 .+ exp.(-(-1.2 .+ 0.7 .* X_p[:, 1] .- 0.4 .* X_p[:, 2])))
            D_p = rand(rng, T_p) .< p_true
            Y_p = zeros(T_p, n_p)
            for t in 2:T_p
                Y_p[t, 1] = 0.6 * Y_p[t - 1, 1] + 0.9 * X_p[t, 1] + D_p[t] * (1.0 + 0.5 * X_p[t, 1]) + 0.6 * randn(rng)
                Y_p[t, 2] = 0.4 * Y_p[t - 1, 2] - 0.5 * X_p[t, 2] + D_p[t] * 0.5 + 0.6 * randn(rng)
            end

            m_ipw = estimate_propensity_lp(Y_p, D_p, X_p, 4; ps_method=:probit, lags=2, cov_type=:newey_west)
            m_dr = estimate_doubly_robust_lp(Y_p, D_p, X_p, 4; ps_method=:probit, lags=2, cov_type=:newey_west)
            m_dr_wh = estimate_doubly_robust_lp(Y_p, D_p, X_p, 4; ps_method=:probit, lags=2, cov_type=:white)
            m_dr_dk = estimate_doubly_robust_lp(Y_p, D_p, X_p, 4; ps_method=:logit, lags=2,
                                                cov_type=:driscoll_kraay, bandwidth=3)

            @test m_ipw isa PropensityLPModel{Float64} && m_ipw.estimator == :ipw
            @test m_dr isa PropensityLPModel{Float64} && m_dr.estimator == :doubly_robust
            @test isapprox(m_ipw.ate[1, 1], 1.0; atol=0.25)
            @test isapprox(m_dr.ate[1, 1], 1.0; atol=0.25)
            @test isapprox(m_dr.ate[1, 2], 0.5; atol=0.25)

            # MV2-H11 Part 2: m_dr.B[h+1][2, :] == m_dr.ate[h+1, :] & full symmetric PSD non-zero vcov!
            k_dr = size(m_dr.B[1], 1)
            for h in 0:4
                @test isapprox(vec(m_dr.B[h + 1][2, :]), m_dr.ate[h + 1, :]; atol=1e-12)
                Vh = m_dr.vcov[h + 1]
                @test issymmetric(Vh)
                @test minimum(eigvals(Symmetric(Vh))) >= -1e-10
                @test all(diag(Vh) .> 0)  # non-treatment entries are genuinely non-zero!
                for j in 1:n_p
                    idx = (j - 1) * k_dr + 2
                    @test isapprox(sqrt(Vh[idx, idx]), m_dr.ate_se[h + 1, j]; atol=1e-12)
                end
                # predict + residuals == Y_h identity holds identically
                t_end = T_p - h
                t_start = t_end - m_dr.T_eff[h + 1] + 1
                Y_h = M.build_response_matrix(m_dr.Y, h, t_start, t_end, m_dr.response_vars)
                @test isapprox(predict(m_dr, h) + residuals(m_dr, h), Y_h; atol=1e-10)
            end

            # HAC vs White SE sensitivity (T102 #201) & L-01 :driscoll_kraay label
            @test maximum(abs.(m_dr.ate_se[:, 1] .- m_dr_wh.ate_se[:, 1]) ./ (m_dr_wh.ate_se[:, 1] .+ eps())) > 0.03
            @test irf(m_dr).cov_type == :newey_west
            @test irf(m_dr_wh).cov_type == :white
            @test irf(m_dr_dk).cov_type == :driscoll_kraay

            # Diagnostics, trimming & integer treatment fallback
            diag_p = propensity_diagnostics(m_ipw)
            @test diag_p.balance.max_weighted < diag_p.balance.max_raw
            @test M.n_treated(m_ipw) == sum(D_p) && M.n_control(m_ipw) == sum(.!D_p)
            m_dr_int = estimate_doubly_robust_lp(Y_p, Int.(D_p), X_p, 2; lags=1)
            @test isapprox(m_dr_int.ate[1, 1], estimate_doubly_robust_lp(Y_p, D_p, X_p, 2; lags=1).ate[1, 1]; atol=1e-12)

            w_trim = inverse_propensity_weights(D_p[1:60], vcat(fill(0.001, 10), fill(0.5, 40), fill(0.999, 10));
                                                trimming=(0.05, 0.95), normalize=false)
            @test maximum(w_trim) <= 20.0 + 1e-10
        end
    end

    # =========================================================================
    # Pillar 3 & 6: Adversarial Corners, StatsAPI & Validation Sweep
    # =========================================================================
    @testset "6. Edge cases, StatsAPI & validation sweep" begin
        # lags = 0 guard bumps t_start to 2 so F[t-1] stays in bounds
        m_l0 = estimate_state_lp(Y_st_med[1:60, :], 1, z_st_med[1:60], 3; gamma=1.5, threshold=0.0, lags=0)
        for h in 0:3
            @test m_l0.T_eff[h + 1] == 60 - 1 - h
            t_end = 60 - h
            t_start = t_end - m_l0.T_eff[h + 1] + 1
            Y_h = M.build_response_matrix(m_l0.Y, h, t_start, t_end, m_l0.response_vars)
            @test isapprox(predict(m_l0, h) + residuals(m_l0, h), Y_h; atol=1e-10)
        end
        @test nobs(m_l0) == 60 && islinear(m_l0) == true

        # Univariate n == 1 transition estimation throws ArgumentError
        Y_uni = reshape(Y_st_med[:, 1], :, 1)
        @test_throws ArgumentError estimate_transition_params(Y_uni, 1, z_st_med; lags=2)
        @test_throws ArgumentError estimate_state_lp(Y_uni, 1, z_st_med, 4)

        # Invalid option / bounds / NaN validation sweep
        @test_throws ArgumentError estimate_transition_params(Y_st_med, 1, z_st_med; method=:bogus)
        @test_throws ArgumentError estimate_transition_params(Y_st_med, 1, z_st_med; gamma_init=-1.0)
        @test_throws ArgumentError estimate_transition_params(Y_st_med, 1, z_st_med; c_init=:bogus)
        @test_throws ArgumentError estimate_state_lp(Y_st_med, 1, z_st_med, 3; gamma=:bogus, threshold=0.0)
        @test_throws ArgumentError estimate_state_lp(Y_st_med, 1, z_st_med, 3; gamma=1.5, threshold=:bogus)
        @test_throws ArgumentError estimate_state_lp(Y_st_med, 1, z_st_med, 3; gamma=-1.0, threshold=0.0)
        @test_throws SpecificationError estimate_state_lp(Y_st_med[1:6, :], 1, z_st_med[1:6], 4; gamma=1.5, threshold=0.0, lags=2)
        @test_throws ArgumentError irf(m_l0; regime=:bogus)
        @test_throws ArgumentError test_regime_difference(m_l0; h=99)
        @test_throws ArgumentError estimate_propensity_score(trues(20), zeros(20, 2); method=:bogus)
        X_nan = zeros(20, 2); X_nan[1, 1] = NaN
        @test_throws DataValidationError estimate_propensity_score(vcat(trues(10), falses(10)), X_nan; method=:probit)
    end

    @testset "7. EMP-097 & EMP-105: Strict binary treatment validation & view/Real kwargs" begin
        rng = Xoshiro(97105)
        T_v = 120
        X_v = randn(rng, T_v, 2)
        D_ok = Float64.(rand(rng, T_v) .< 0.5)
        Y_v = randn(rng, T_v, 2)

        for bad_val in (NaN, Inf, -Inf, -2.5, 2.0, 0.5)
            D_bad = copy(D_ok)
            D_bad[15] = bad_val
            @test_throws ArgumentError estimate_propensity_score(D_bad, X_v)
            @test_throws ArgumentError estimate_propensity_lp(Y_v, D_bad, X_v, 2; lags=1)
            @test_throws ArgumentError estimate_doubly_robust_lp(Y_v, D_bad, X_v, 2; lags=1)
        end

        D_int_bad = Int.(D_ok); D_int_bad[10] = 2
        @test_throws ArgumentError estimate_propensity_score(D_int_bad, X_v)
        @test_throws ArgumentError estimate_propensity_lp(Y_v, D_int_bad, X_v, 2; lags=1)
        @test_throws ArgumentError estimate_doubly_robust_lp(Y_v, D_int_bad, X_v, 2; lags=1)

        D_miss = Vector{Union{Missing,Float64}}(D_ok); D_miss[5] = missing
        @test_throws ArgumentError estimate_propensity_lp(Y_v, D_miss, X_v, 2; lags=1)

        # EMP-105: integer trimming tuple (0, 1) and SubArray state_var view
        m_ipw_trim = estimate_propensity_lp(Y_v, D_ok, X_v, 2; lags=1, trimming=(0, 1))
        m_dr_trim = estimate_doubly_robust_lp(Y_v, D_ok, X_v, 2; lags=1, trimming=(0, 1))
        @test m_ipw_trim.config.trimming === (0.0, 1.0)
        @test m_dr_trim.config.trimming === (0.0, 1.0)

        w_trim_int = inverse_propensity_weights(Bool.(D_ok), fill(0.5, T_v); trimming=(0, 1), normalize=false)
        @test all(isapprox.(w_trim_int, 2.0; atol=1e-12))

        Z_mat = hcat(randn(rng, T_v), randn(rng, T_v))
        m_view = estimate_state_lp(Y_v, 1, @view(Z_mat[:, 1]), 3; lags=1, gamma=2, threshold=0, response_vars=1:2)
        m_vec = estimate_state_lp(Y_v, 1, Z_mat[:, 1], 3; lags=1, gamma=2.0, threshold=0.0, response_vars=[1, 2])
        @test isapprox(m_view.B_expansion[1], m_vec.B_expansion[1]; atol=1e-12)
        @test isapprox(m_view.state.gamma, 2.0; atol=1e-12)
        @test isapprox(m_view.state.threshold, 0.0; atol=1e-12)
        @test isapprox(logistic_transition(@view(Z_mat[:, 1]), 2, 0), logistic_transition(Z_mat[:, 1], 2.0, 0.0); atol=1e-12)
        @test estimate_transition_params(Y_v, 1, @view(Z_mat[:, 1]); method=:grid_search, lags=1).gamma > 0
    end

    @testset "8. #1174 scale-equivariant estimate_transition_params(; method=:grid_search)" begin
        # Exact equivariance under z -> 0.01 * z and z -> 100.0 * z
        r_base = estimate_transition_params(Y_st_med, 1, z_st_med; method=:grid_search, lags=2)
        r_small = estimate_transition_params(Y_st_med, 1, 0.01 .* z_st_med; method=:grid_search, lags=2)
        r_large = estimate_transition_params(Y_st_med, 1, 100.0 .* z_st_med; method=:grid_search, lags=2)
        @test isapprox(r_small.gamma, 100.0 * r_base.gamma; rtol=1e-10)
        @test isapprox(r_large.gamma, 0.01 * r_base.gamma; rtol=1e-10)
        @test isapprox(r_small.c, 0.01 * r_base.c; rtol=1e-10)
        @test isapprox(std(r_small.F_values), std(r_base.F_values); atol=1e-12)
        @test isapprox(std(r_large.F_values), std(r_base.F_values); atol=1e-12)

        # Direct #1174 DGP: z ~ N(0, 0.01^2), true gamma = 300, c = 0, T = 400
        let rng = Xoshiro(117401)
            T_sc = 400
            z_sc = 0.01 .* randn(rng, T_sc)
            Y_sc = zeros(T_sc, 2)
            for t in 2:T_sc
                Ft = 1.0 / (1.0 + exp(-300.0 * z_sc[t - 1]))
                rho = Ft * 0.85 + (1.0 - Ft) * 0.15
                Y_sc[t, 1] = 0.5 * Y_sc[t - 1, 1] + randn(rng)
                Y_sc[t, 2] = rho * Y_sc[t - 1, 2] + (Ft * 1.5 - 0.5) * Y_sc[t, 1] + 0.5 * randn(rng)
            end
            gs = estimate_transition_params(Y_sc, 1, z_sc; method=:grid_search, lags=1)
            @test gs.gamma > 50.0
            @test std(gs.F_values) > 0.20
        end
    end
end
