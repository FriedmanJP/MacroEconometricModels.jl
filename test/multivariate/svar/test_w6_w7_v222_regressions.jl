# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# v2.2.2 regression tests for W6 (EMP-073..075, EMP-077, EMP-080, EMP-081)
# and W7 (EMP-083..087, EMP-089, EMP-091..094).

using Test
using MacroEconometricModels
using Distributions
using LinearAlgebra
using Random
using Statistics
using StatsAPI

const _W67 = MacroEconometricModels

@testset "W6/W7 v2.2.2 Regressions (EMP-073..EMP-094)" begin
    @testset "EMP-073: conditional_forecast driving_shocks feasibility & BVAR R_Sc*R_Sc' weight" begin
        rng = Xoshiro(7301)
        Y = dgp_var(rng; A=[0.5 0.0; 0.3 0.5], B0=[1.0 0.0; 0.5 1.0], T=200).Y
        mv = estimate_var(Y, 1)
        # Hard condition on var 1 at h=1 cannot be hit by Cholesky shock 2 alone (zero impact)
        c_infeas = [forecast_condition(1, 1, 2.0)]
        @test_throws ArgumentError conditional_forecast(mv, c_infeas, 4;
                                                        driving_shocks=[2], n_sim=50, seed=1)
        # Even r == 0 is infeasible when non-driving shock 1 is unconditional on var 1 at h=1
        unc = StatsAPI.predict(mv, 4)
        c_zero_infeas = [forecast_condition(1, 1, unc[1, 1])]
        @test_throws ArgumentError conditional_forecast(mv, c_zero_infeas, 4;
                                                        driving_shocks=[2], n_sim=50, seed=1)
        # Feasible hard condition (shock 1 hits var 1 at h=1 exactly) has zero CI width
        cf_feas = conditional_forecast(mv, c_infeas, 4; driving_shocks=[1], n_sim=100, seed=2)
        @test cf_feas.forecast[1, 1] ≈ 2.0 atol=1e-9
        @test cf_feas.ci_upper[1, 1] - cf_feas.ci_lower[1, 1] < 1e-8

        # Exact BVAR marginal likelihood includes R_Sc * R_Sc'
        R = [1.0 2.0; 0.0 1.5]
        r_vec = [0.5, -0.3]
        om = [0.25, 0.5]
        _, _, ll_drv = _W67._cf_scenario_distribution_ll(R, r_vec, om, [1], 2, 1)
        _, _, ll_full = _W67._cf_shock_distribution_ll(R, r_vec, om)
        @test ll_drv ≈ ll_full atol=1e-12
    end

    @testset "EMP-074: QVAR analytical IRF evaluates impact A0 at tau_profile[1]" begin
        rng = Xoshiro(7401)
        T_q = 350
        Y = zeros(T_q, 2)
        for t in 2:T_q
            e1 = randn(rng)
            e2 = randn(rng) * (1.0 + 0.8 * (e1 > 0))
            Y[t, 1] = 0.4 * Y[t - 1, 1] + e1
            Y[t, 2] = 0.3 * Y[t - 1, 2] + (0.2 + 0.6 * (e1 > 0)) * e1 + e2
        end
        qv = estimate_qvar(Y, 1, [0.10, 0.50, 0.90]; seed=11)
        A0_lo = inv(qv.A0_list[1])
        A0_hi = inv(qv.A0_list[3])
        ir_lo = irf(qv, 4; tau_profile=0.10, baseline_tau=0.50, method=:analytical)
        ir_hi = irf(qv, 4; tau_profile=0.90, baseline_tau=0.50, method=:analytical)
        @test ir_lo.values[1, :, :] ≈ A0_lo atol=1e-10
        @test ir_hi.values[1, :, :] ≈ A0_hi atol=1e-10
        @test !isapprox(ir_lo.values[1, :, :], ir_hi.values[1, :, :]; atol=1e-4)
    end

    @testset "EMP-075: Minnesota fixed diffuse intercept & calibrated IW prior mean" begin
        rng = Xoshiro(7501)
        n = 5
        Y = 10.0 .+ dgp_var(rng; A=0.5 * Matrix{Float64}(I, n, n),
                            B0=Matrix{Float64}(I, n, n), T=120).Y
        h0 = MinnesotaHyperparameters(tau=0.2, lambda=1.0, mu=0.0, omega=1.0)
        h10 = MinnesotaHyperparameters(tau=0.2, lambda=1.0, mu=10.0, omega=1.0)
        h100 = MinnesotaHyperparameters(tau=0.2, lambda=1.0, mu=100.0, omega=1.0)
        h1e4 = MinnesotaHyperparameters(tau=0.2, lambda=1.0, mu=1e4, omega=1.0)
        l0 = log_marginal_likelihood(Y, 1, h0)
        l10 = log_marginal_likelihood(Y, 1, h10)
        l100 = log_marginal_likelihood(Y, 1, h100)
        l1e4 = log_marginal_likelihood(Y, 1, h1e4)
        @test abs(l100 - l10) < 3.0
        @test abs(l1e4 - l100) < 0.1
        @test isapprox(l1e4, l0; atol=1e-3)

        # Calibrated IW prior mean E[Σ] = S_prior / (nu_prior - n - 1) ≈ diag(σ̂²) (no 1/(n-1) shrinkage)
        Yd, Xd = _W67.gen_dummy_obs(Y, 1, h10)
        k = size(Xd, 2)
        nu_prior = size(Yd, 1) - k
        sigmas = [_W67.univariate_ar_variance(@view Y[:, i]) for i in 1:n]
        Bp = (Xd' * Xd) \ (Xd' * Yd)
        Sp = (Yd - Xd * Bp)' * (Yd - Xd * Bp)
        E_Sig = Sp ./ (nu_prior - n - 1)
        @test isapprox(diag(E_Sig), sigmas .^ 2; rtol=0.10)
    end

    @testset "EMP-077: identify_svec handles α_⊥ ∈ col(β)" begin
        rng = Xoshiro(7701)
        alpha = reshape([-0.3, 0.0], 2, 1)
        beta = reshape([0.0, 1.0], 2, 1)
        G1 = [0.0 0.0; 0.5 0.0]
        Sigma = Matrix{Float64}(I, 2, 2)
        T_v = 80
        Y = randn(rng, T_v, 2)
        U = randn(rng, T_v - 2, 2)
        mu = zeros(2)
        vm = VECMModel{Float64}(
            Y, 2, 1, alpha, beta, alpha * beta', [G1], mu, U, Sigma,
            0.0, 0.0, 0.0, 0.0, :constant, :johansen, nothing, ["y1", "y2"])
        sv = identify_svec(vm)
        @test maximum(abs, sv.B0 * sv.B0' - Sigma) < 1e-10
        @test maximum(abs, (sv.Xi * sv.B0)[:, 2]) < 1e-10
        @test norm(sv.Q' * sv.Q - I(2)) < 1e-10
    end

    @testset "EMP-080: VECM restriction dimension & rank validation" begin
        rng = Xoshiro(8001)
        d = dgp_vecm(rng; T=200)
        vm = estimate_vecm(d.Y, 2; rank=1)
        n = nvars(vm)
        H_over = Matrix{Float64}(I, n, n)
        H_over = hcat(H_over, ones(n))
        H_collinear = hcat(ones(n), ones(n))
        @test_throws ArgumentError test_beta_restriction(vm, H_over)
        @test_throws ArgumentError test_beta_restriction(vm, H_collinear)
        @test_throws ArgumentError test_alpha_restriction(vm, H_over)
        @test_throws ArgumentError test_alpha_restriction(vm, H_collinear)
        @test_throws ArgumentError test_joint_restriction(vm, H_over, Matrix{Float64}(I, n, n))
        @test_throws ArgumentError test_joint_restriction(vm, Matrix{Float64}(I, n, n), H_collinear)
        @test_throws ArgumentError test_known_beta(vm, zeros(n, 1))
    end

    @testset "EMP-081: MFVARPosterior fevd/hd & generalized_fevd n_draws" begin
        rng = Xoshiro(8101)
        Y = dgp_var(rng; A=[0.4 0.1; 0.05 0.35], B0=Matrix{Float64}(I, 2, 2), T=60).Y
        Ym = copy(Y)
        for t in 1:size(Ym, 1)
            t % 3 != 0 && (Ym[t, 2] = NaN)
        end
        post_mf = estimate_mfvar(Ym, 1; low_freq=[2], freq_ratio=3, n_draws=20, burnin=10, seed=81)
        fv_mf = fevd(post_mf, 4; n_draws=10)
        @test fv_mf isa BayesianFEVD
        @test size(fv_mf.point_estimate) == (2, 2, 4)
        hd_mf = historical_decomposition(post_mf, 10; n_draws=10)
        @test hd_mf isa BayesianHistoricalDecomposition
        @test size(hd_mf.point_estimate) == (10, 2, 2)

        post_b = estimate_bvar(Y, 1; n_draws=30, seed=82)
        gfv = generalized_fevd(post_b, 4; n_draws=12)
        @test gfv.n_requested == 12
        @test_throws ArgumentError generalized_fevd(post_b, 4; n_draws=0)
    end

    @testset "EMP-083 & EMP-094: identify_proxy/proxy_ar_band missing & subsample reliability" begin
        rng = Xoshiro(8301)
        B_t = [1.0 0.3 0.2; 0.5 1.0 0.1; 0.4 0.2 1.0]
        T_p = 250
        eps_p = randn(rng, T_p, 3)
        Y = zeros(T_p, 3)
        for t in 2:T_p
            Y[t, :] = 0.4 .* Y[t - 1, :] + B_t * eps_p[t, :]
        end
        z = 0.8 .* eps_p[2:end, 1] .+ 0.6 .* randn(rng, T_p - 1)
        mv = estimate_var(Y, 1; varnames=["y1", "y2", "y3"])
        T_eff = effective_nobs(mv)
        z_miss = Union{Missing,Float64}[t <= 10 ? missing : z[t] for t in 1:T_eff]
        Z_miss = reshape(z_miss, :, 1)
        z_nan = Float64[ismissing(v) ? NaN : v for v in z_miss]
        Z_nan = reshape(z_nan, :, 1)

        r_miss = identify_proxy(mv, z_miss)
        r_nan = identify_proxy(mv, z_nan)
        @test r_miss.b1 ≈ r_nan.b1 atol=1e-12
        @test r_miss.Q ≈ r_nan.Q atol=1e-12

        p_miss = identify_proxy(mv, Z_miss; align=true)
        p_nan = identify_proxy(mv, Z_nan; align=true)
        @test p_miss.B0 ≈ p_nan.B0 atol=1e-12
        @test p_miss.reliability ≈ p_nan.reliability atol=1e-12
        @test_throws ArgumentError proxy_ar_band(mv, z_miss; horizon=2)
        @test_throws ArgumentError proxy_ar_band(mv, Z_miss; horizon=2)

        # EMP-094: reliability uses active subsample covariance (never > 1 raw before clamp)
        U_hi = copy(mv.U)
        U_hi[1:120, :] .*= 0.1
        U_hi[121:end, :] .*= 4.0
        mv_hi = VARModel(mv.Y, mv.p, mv.B, U_hi, (U_hi' * U_hi) / (T_eff - 4),
                         mv.aic, mv.bic, mv.hqic, mv.varnames)
        z_sub = Union{Missing,Float64}[t <= 120 ? missing : 0.9 * U_hi[t, 1] + 0.2 * randn(rng) for t in 1:T_eff]
        Z_sub = reshape(z_sub, :, 1)
        res_sub = identify_proxy(mv_hi, Z_sub; align=true)
        mask_sub = .!ismissing.(z_sub)
        Uc = U_hi[mask_sub, :] .- mean(U_hi[mask_sub, :]; dims=1)
        Zc = Float64.(z_sub[mask_sub]) .- mean(Float64.(z_sub[mask_sub]))
        df_sub = count(mask_sub) - 1
        Suz = (Uc' * reshape(Zc, :, 1)) / df_sub
        Sig_sub = (Uc' * Uc) / df_sub
        Sig_z = (reshape(Zc, :, 1)' * reshape(Zc, :, 1)) / df_sub
        raw_rel = tr(Suz' * inv(Sig_sub) * Suz * inv(Sig_z))
        @test 0.0 <= raw_rel <= 1.0
        @test res_sub.reliability ≈ raw_rel atol=1e-10
    end

    @testset "EMP-084: label_shocks(::LMSSVARResult) keeps B0/Q/shocks/theta/dist_params sign-consistent" begin
        rng = Xoshiro(8401)
        T_obs = 400
        e1 = (rand(rng, Chisq(3), T_obs) .- 3.0) ./ sqrt(6.0)
        e2 = -(rand(rng, Chisq(3), T_obs) .- 3.0) ./ sqrt(6.0)
        B0_t = [1.0 0.6; -0.5 0.9]
        Y2 = zeros(T_obs, 2)
        for t in 2:T_obs
            Y2[t, :] = 0.4 .* Y2[t - 1, :] + B0_t * [e1[t], e2[t]]
        end
        vm2 = estimate_var(Y2, 1; varnames=["x1", "x2"])
        lms = estimate_lms_svar(vm2; distributions=[:skew_normal, :skew_normal],
                                n_starts=2, max_iter=300, seed=705)
        restr = SVARRestrictions(2; signs=[sign_restriction(1, 1, :negative; horizon=0),
                                           sign_restriction(2, 2, :positive; horizon=0)])
        lms_lab = label_shocks(lms; by=:restrictions, restrictions=restr)
        k = size(lms_lab.Pi, 1)
        n = 2
        n_pi = n * k
        n_beta = n * (n - 1)
        B_th = _W67._lms_B_from_beta(lms_lab.theta[(n_pi + 1):(n_pi + n_beta)], n)
        B0_th = B_th * Diagonal(lms_lab.theta[(n_pi + n_beta + 1):(n_pi + n_beta + n)])
        @test norm(B0_th - lms_lab.B0) < 1e-12
        @test norm(lms_lab.B - B_th) < 1e-12
        @test lms_lab.B0[1, 1] < 0
        @test lms_lab.B0[2, 2] > 0
        for j in 1:n
            s_col = lms_lab.shocks[:, j]
            emp_sk = mean(((s_col .- mean(s_col)) ./ std(s_col)) .^ 3)
            @test sign(emp_sk) == sign(lms_lab.dist_params[j][1])
        end
    end

    @testset "EMP-085: ADRR importance weights in closure identify_narrative & BVAR :sign/:narrative" begin
        rng = Xoshiro(8501)
        Y = dgp_var(rng; A=[0.4 0.1; 0.05 0.35], B0=[1.0 0.0; 0.4 1.0], T=120).Y
        mv = estimate_var(Y, 1)
        s_fn = ir -> ir[1, 1, 1] > 0
        # Nontrivial shock-sign narrative restriction at t=10
        n_fn = sh -> sh[10, 1] > 0
        s_nar = identify_narrative(mv, s_fn, n_fn, 4; store_all=true, max_draws=200,
                                   n_narrative_sims=200, seed=851)
        @test sum(s_nar.weights) ≈ 1.0 atol=1e-12
        @test s_nar.ess > 0
        @test maximum(s_nar.weights) - minimum(s_nar.weights) > 0.0
        s_unif = identify_narrative(mv, s_fn, n_fn, 4; store_all=true, max_draws=200,
                                    compute_weights=false, seed=851)
        @test maximum(s_unif.weights) - minimum(s_unif.weights) < 1e-12

        post = estimate_bvar(Y, 1; n_draws=25, seed=852)
        bir_n = irf(post, 4; method=:narrative, check_func=s_fn, narrative_check=n_fn,
                    max_draws=40, seed=853)
        @test bir_n._weights !== nothing
        @test sum(bir_n._weights) ≈ 1.0 atol=1e-12
        @test maximum(bir_n._weights) - minimum(bir_n._weights) > 0.0
        bir_s = irf(post, 4; method=:sign, check_func=s_fn, max_draws=40, seed=854)
        @test bir_s._weights !== nothing
        @test sum(bir_s._weights) ≈ 1.0 atol=1e-12
        bf_n = fevd(post, 4; method=:narrative, check_func=s_fn, narrative_check=n_fn,
                    max_draws=40, seed=853)
        @test bf_n isa BayesianFEVD
        @test all(isfinite, bf_n.point_estimate)
    end

    @testset "EMP-086: MS-SVAR empirical Sigma_emp & clamped _k_regime_restricted_ml" begin
        rng = Xoshiro(8601)
        B_ms = [1.0 0.3; -0.2 1.0]
        T_ms = 600
        Y_ms = zeros(T_ms, 2)
        sds = ([1.0, 1.0], [sqrt(0.4), sqrt(3.0)], [sqrt(2.5), sqrt(0.5)])
        for t in 2:T_ms
            reg = t <= 200 ? 1 : (t <= 400 ? 2 : 3)
            u_t = B_ms * (sds[reg] .* randn(rng, 2))
            Y_ms[t, :] = 0.25 .* Y_ms[t - 1, :] + u_t
        end
        mv_ms = estimate_var(Y_ms, 1)
        ms3 = identify_markov_switching(mv_ms; n_regimes=3, n_starts=2, max_iter=60, rng=Xoshiro(8602))
        @test length(ms3.Sigma_emp) == 3
        max_diff_struct = maximum(norm(ms3.Sigma_regimes[k] - ms3.B0 * Diagonal(ms3.Lambda[k]) * ms3.B0') for k in 1:3)
        max_diff_emp = maximum(norm(ms3.Sigma_emp[k] - ms3.B0 * Diagonal(ms3.Lambda[k]) * ms3.B0') for k in 1:3)
        @test max_diff_struct < 1e-6
        @test max_diff_emp > 1e-4
        lr_ms = test_restrictions(ms3, [NaN 0.0; NaN NaN])
        @test isfinite(lr_ms.statistic) && isfinite(lr_ms.pvalue)
        # Direct call with empirical covariances must never overflow exp(p)
        Tks = vec(sum(ms3.regime_probs; dims=1))
        ll_r, _ = _W67._k_regime_restricted_ml(ms3.B0, ms3.Lambda, BitMatrix([false true; false false]),
                                               ms3.Sigma_emp, Tks; max_iter=100)
        @test isfinite(ll_r)
    end

    @testset "EMP-087: Blanchard-Quah delta-method SE & mixed-pattern validation" begin
        B_bq = [1.0 0.0; 0.3 1.0]
        A_bq = [0.85 0.05; 0.0 0.80]
        pat_bq = blanchard_quah_pattern(2)
        R_mc = 40
        b12_hats = Vector{Float64}(undef, R_mc)
        se12_hats = Vector{Float64}(undef, R_mc)
        for r in 1:R_mc
            Yr = dgp_var(Xoshiro(8700 + r); A=A_bq, B0=B_bq, T=150).Y
            mr = estimate_var(Yr, 1)
            sr = estimate_svar(mr, pat_bq; rng=Xoshiro(8700 + r))
            b12_hats[r] = sr.B[1, 2]
            se12_hats[r] = sr.se[1, 4]
        end
        ratio = mean(se12_hats) / std(b12_hats)
        @test 0.4 <= ratio <= 2.5

        # Mixed short+long-run pattern must throw even with explicit long_run_matrix
        Y3 = dgp_var(Xoshiro(8799); A=0.3 * Matrix{Float64}(I, 3, 3), T=120).Y
        m3 = estimate_var(Y3, 1)
        A_mix = Matrix{Float64}(I, 3, 3)
        B_mix = [NaN NaN NaN; 0.0 NaN NaN; NaN NaN NaN]
        lr_mix = fill(NaN, 3, 3)
        lr_mix[1, 2] = 0.0
        lr_mix[1, 3] = 0.0
        pat_mix = SVARPattern(A_mix, B_mix; long_run=lr_mix)
        @test_throws ArgumentError estimate_svar(m3, pat_mix; long_run_matrix=Matrix{Float64}(I, 3, 3))
    end

    @testset "EMP-089: SVSVARResult shared interface & O(n) det=-1 reflection preservation" begin
        rng = Xoshiro(8901)
        T_sv = 150
        Y = randn(rng, T_sv, 2)
        sv = estimate_sv_svar(Y, 1; max_iter=2, gibbs_burn=2, gibbs_draws=10,
                              init=:haar, theta_grid=0, rng=Xoshiro(8902))
        @test sv.B0 === sv.B
        @test :B0 in propertynames(sv)
        @test size(sv.residuals) == (T_sv - 1, 2)
        @test size(sv.shocks) == (T_sv - 1, 2)
        @test test_shock_gaussianity(sv) isa IdentifiabilityTestResult
        @test test_gaussian_shock_count(sv) isa IdentifiabilityTestResult
        X_info = randn(rng, T_sv - 1, 6)
        @test test_sufficient_information(sv, X_info) isa SufficientInformationTestResult
        @test test_shock_independence(sv; max_lag=3, rng=Xoshiro(8903)) isa IdentifiabilityTestResult

        # Verify _svsvar_Q round-trips det(Q) = -1 without flipping column signs
        Q_neg = [1.0 0.0; 0.0 -1.0]
        S_last = Diagonal([1.0, -1.0])
        th = _W67._orthogonal_to_givens(Q_neg * S_last, 2)
        Q_rec = _W67._svsvar_Q(th, 2, true)
        @test det(Q_rec) ≈ -1.0 atol=1e-12
        @test norm(Q_rec - Q_neg) < 1e-12
    end

    @testset "EMP-091: test_lambda_distinct calibrated size under K=4 equal-lambda null" begin
        n_rep = 80
        n_rej = 0
        for r in 1:n_rep
            rng = Xoshiro(9100 + r)
            B_t = [1.0 0.3; -0.2 1.0]
            U = vcat(
                randn(rng, 100, 2) * B_t' .* 1.0,
                randn(rng, 100, 2) * B_t' .* 1.5,
                randn(rng, 100, 2) * B_t' .* 2.0,
                randn(rng, 100, 2) * B_t' .* 2.5,
            )
            Y = zeros(400, 2)
            for t in 2:400
                Y[t, :] = 0.2 .* Y[t - 1, :] .+ U[t, :]
            end
            regs = vcat(fill(1, 100), fill(2, 100), fill(3, 100), fill(4, 100))[2:end]
            ev = identify_external_volatility(estimate_var(Y, 1), regs; regimes=4)
            pv = test_lambda_distinct(ev; pairs=[(1, 2)]).pvalue[1]
            n_rej += Int(pv < 0.05)
        end
        size_est = n_rej / n_rep
        @test size_est <= 0.13
    end

    @testset "EMP-092: identify_lewis_tvv rejects lags=[0]" begin
        rng = Xoshiro(9201)
        mv = estimate_var(randn(rng, 250, 2), 1)
        @test_throws ArgumentError identify_lewis_tvv(mv; lags=[0], n_starts=2)
        st, weak = _W67._tvv_strength(randn(rng, 200, 2), [0])
        @test st == 0.0
        @test weak == true
    end

    @testset "EMP-093 & EMP-094: Float32 Arias, duplicate zeros, 0=0 bounds, scalar Int, label_stability" begin
        rng = Xoshiro(9301)
        Y32 = Float32.(dgp_var(rng; A=0.3 * Matrix{Float64}(I, 3, 3), T=120).Y)
        m32 = estimate_var(Y32, 1)
        r32 = SVARRestrictions(3;
            zeros=[zero_restriction(1, 2; horizon=0)],
            signs=[sign_restriction(1, 1, :positive; horizon=0)])
        ares32 = identify_arias(m32, r32, 4; n_draws=10, n_rotations=50, rng=Xoshiro(9302))
        @test ares32 isa AriasSVARResult{Float32}

        # Duplicate zero restrictions match check_identification (:set) without crashing _AriasSVARSetup
        Y3 = dgp_var(Xoshiro(9303); A=0.3 * Matrix{Float64}(I, 3, 3), T=120).Y
        m3 = estimate_var(Y3, 1)
        r_dup = SVARRestrictions(3;
            zeros=[zero_restriction(1, 2; horizon=0),
                   zero_restriction(1, 2; horizon=0),
                   zero_restriction(1, 2; horizon=0)],
            signs=[sign_restriction(1, 1, :positive; horizon=0)])
        @test check_identification(m3, r_dup).status === :set
        a_dup = identify_arias(m3, r_dup, 4; n_draws=10, n_rotations=50, rng=Xoshiro(9304))
        @test length(a_dup.Q_draws) == 10

        # EMP-094: scalar Int in narrative_shock_restriction
        nsr = narrative_shock_restriction(1, 15, :positive)
        @test nsr.dates == [15]
        @test_throws ArgumentError narrative_shock_restriction(1, true, :positive)

        # EMP-094: _n2_identified_set_bounds handles literal 0=0 equality (A_1 = 0 => AplusZeroRestriction row is zero)
        Y2 = dgp_var(Xoshiro(9401); A=0.3 * Matrix{Float64}(I, 2, 2),
                     B0=Matrix{Float64}(I, 2, 2), T=120).Y
        m2 = estimate_var(Y2, 1)
        m2_zeroA = VARModel(m2.Y, 1, zeros(Float64, 3, 2), m2.U, m2.Sigma,
                            m2.aic, m2.bic, m2.hqic, m2.varnames)
        r_zero_eq = SVARRestrictions(2; zeros=[AplusZeroRestriction(1, 1, 1)],
                                     signs=[sign_restriction(1, 1, :positive; horizon=0)])
        lo_rb, hi_rb = _W67._n2_identified_set_bounds(m2_zeroA, r_zero_eq, 3)
        @test all(lo_rb .<= hi_rb)

        # EMP-094: test_label_stability accepts :lms, :lewis_tvv, :sv_em, :lanne_luoto_gmm
        for meth in (:lms, :lewis_tvv, :sv_em, :lanne_luoto_gmm)
            err_msg = try
                _W67._identify_for_method(m2, meth; rng=Xoshiro(9402),
                                          max_iter=2, gibbs_burn=2, gibbs_draws=10, theta_grid=0)
                ""
            catch e
                e isa ArgumentError ? sprint(showerror, e) : ""
            end
            @test !occursin("unknown identification method", err_msg)
        end
        res_ls = test_label_stability(m2; method=:lewis_tvv, n_boot=2, seed=9402)
        @test res_ls isa IdentifiabilityTestResult
    end
end
