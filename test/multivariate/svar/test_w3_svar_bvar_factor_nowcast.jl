# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Wave 3 (#1110) 6-pillar audit tests: BVAR/TVP-VAR/MF-VAR, SVAR/IRF/FEVD/HD,
# Factor/FAVAR/QFAVAR, and Nowcasting.

using Test, MacroEconometricModels, Random, LinearAlgebra, Statistics, Distributions

@testset "AUD-W3 (#1110): SVAR, BVAR, TVP-VAR, Factor/FAVAR & Nowcast Correctness" begin

    # =========================================================================
    # G2, G8 & D7: TVP-VAR medium system, diffuse BVAR warning, Minnesota mu=0, MF-VAR Inf
    # =========================================================================
    @testset "G2, G8 & D7: TVP-VAR default n_train, diffuse BVAR, Minnesota mu=0, MF-VAR Inf" begin
        rng = Xoshiro(33101)
        # G2: medium (n=6, p=4, T=80) TVP-VAR succeeds with default n_train=0 (previously singular)
        A6 = 0.25 * Matrix{Float64}(I, 6, 6)
        Y6 = dgp_var(rng; A=A6, B0=Matrix{Float64}(I, 6, 6), T=80).Y
        post_tvp = estimate_tvpvar(Y6, 4; n_draws=10, burnin=10, rng=Xoshiro(33102))
        @test post_tvp isa TVPVARPosterior{Float64}
        @test all(isfinite, post_tvp.B_draws)

        # G1: shrinkage Minnesota BVAR still works when T_eff <= 1 + n*p (allow_underdetermined=true)
        Y_small = dgp_var(Xoshiro(33103); A=0.3 * Matrix{Float64}(I, 4, 4),
                          B0=Matrix{Float64}(I, 4, 4), T=14).Y
        post_mn = estimate_bvar(Y_small, 3; prior=:minnesota, n_draws=15, sampler=:direct,
                                rng=Xoshiro(33104))
        @test post_mn isa BVARPosterior{Float64}
        @test all(isfinite, post_mn.B_draws)

        # G8: diffuse BVAR warns clearly when n <= nu_post < n + 2 (IW mean does not exist)
        # n=3, p=1 => k=4. Need T_eff - k == 3 (== n) => T_obs = p + k + 3 = 8
        Y_diff = dgp_var(Xoshiro(33105); A=0.3 * Matrix{Float64}(I, 3, 3),
                         B0=Matrix{Float64}(I, 3, 3), T=8).Y
        post_d = @test_logs (:warn, r"posterior mean|nu_post|ν_post") match_mode=:any estimate_bvar(
            Y_diff, 1; prior=:diffuse, n_draws=10, sampler=:direct, rng=Xoshiro(33106))
        @test post_d isa BVARPosterior{Float64}

        # D7: Minnesota hyper.mu == 0 retains full-rank diffuse intercept dummy & finite LML
        Y_mu = dgp_var(Xoshiro(33107); A=[0.5 0.1; 0.0 0.4], B0=Matrix{Float64}(I, 2, 2), T=60).Y
        hyp0 = MinnesotaHyperparameters(; tau=0.2, decay=1.0, lambda=1.0, mu=0.0, omega=1.0)
        Y_d, X_d = MacroEconometricModels.gen_dummy_obs(Y_mu, 2, hyp0)
        @test rank(X_d) == size(X_d, 2)
        lml0 = log_marginal_likelihood(Y_mu, 2, hyp0)
        @test isfinite(lml0)

        # G8: MF-VAR rejects Inf/-Inf up front
        Y_mf = copy(Y_mu)
        Y_mf[5, 1] = Inf
        @test_throws ArgumentError estimate_mfvar(Y_mf, 1; low_freq=[2], n_draws=10, burnin=5)
    end

    # =========================================================================
    # H1 & H2: register_identification!, kwarg forwarding, unknown kwarg rejection, BVAR seed
    # =========================================================================
    @testset "H1 & H2: SVAR registry dispatch, kwarg forwarding, unknown kwargs & BVAR seed" begin
        rng = Xoshiro(33108)
        # Skew-t innovations so :skew_normal and :student_t yield distinct Q estimates
        T_ng = 300
        eps_ng = hcat(
            rand(rng, Distributions.TDist(4.0), T_ng),
            (rand(rng, Distributions.Exponential(1.0), T_ng) .- 1.0)
        )
        A_ng = [0.4 0.1; 0.05 0.35]
        B0_ng = [1.0 0.4; -0.3 1.0]
        Y_ng = zeros(T_ng, 2)
        for t in 2:T_ng
            Y_ng[t, :] = A_ng * Y_ng[t - 1, :] + B0_ng * eps_ng[t, :]
        end
        m_ng = estimate_var(Y_ng, 1)

        # H1: distribution kwarg forwarded through irf(::VARModel; method=:nongaussian_ml)
        ir_st = irf(m_ng, 8; method=:nongaussian_ml, distribution=:student_t, seed=11)
        ir_sn = irf(m_ng, 8; method=:nongaussian_ml, distribution=:skew_normal, seed=11)
        @test !(ir_st.values ≈ ir_sn.values)

        # H1: :fastica contrast and :sobi lags forwarded without error
        Q_ic1 = MacroEconometricModels.compute_Q(m_ng, :fastica; contrast=:logcosh, seed=12)
        Q_ic2 = MacroEconometricModels.compute_Q(m_ng, :fastica; contrast=:kurtosis, seed=12)
        @test size(Q_ic1) == (2, 2) && size(Q_ic2) == (2, 2)
        Q_sb = MacroEconometricModels.compute_Q(m_ng, :sobi; lags=1:4)
        @test size(Q_sb) == (2, 2) && norm(Q_sb' * Q_sb - I) < 1e-6

        # H1: unrecognized kwargs rejected with ArgumentError across irf/fevd/hd/compute_Q
        @test_throws ArgumentError irf(m_ng, 8; ci_methd=:bootstrap)
        @test_throws ArgumentError fevd(m_ng, 8; bogus_kw=1)
        @test_throws ArgumentError historical_decomposition(m_ng, 10; bogus_kw=1)
        @test_throws ArgumentError MacroEconometricModels.compute_Q(m_ng, :cholesky; bogus_kw=1)
        @test_throws ArgumentError MacroEconometricModels.compute_Q(m_ng, :cholesky; Q=Matrix{Float64}(I, 2, 2), bogus_kw=1)

        # H1: register_identification! with compute_fn dynamically dispatches through compute_Q & irf
        theta_c = 0.35
        Q_custom_ref = [cos(theta_c) -sin(theta_c); sin(theta_c) cos(theta_c)]
        custom_sym = :_w3_custom_rot_test
        try
            register_identification!(IdentificationMethod(
                custom_sym, false, false, false;
                compute_fn=(m; angle=theta_c) -> [cos(angle) -sin(angle); sin(angle) cos(angle)]
            ))
            Q_got = MacroEconometricModels.compute_Q(m_ng, custom_sym; angle=theta_c)
            @test Q_got ≈ Q_custom_ref atol=1e-12
            ir_cust = irf(m_ng, 6; method=custom_sym, angle=theta_c)
            ir_ref = irf(m_ng, 6; Q=Q_custom_ref)
            @test ir_cust.values ≈ ir_ref.values atol=1e-12
            @test_throws ArgumentError irf(m_ng, 6; method=custom_sym, bad_arg=1)
        finally
            delete!(MacroEconometricModels.IDENTIFICATION_REGISTRY, custom_sym)
        end

        # H2: irf(::BVARPosterior; seed=...) and fevd(::BVARPosterior; seed=...) bit-for-bit reproducible & 1T == NT
        post = estimate_bvar(m_ng.Y, 1; n_draws=30, sampler=:direct, rng=Xoshiro(33109))
        chk_pos = arr -> arr[1, 1, 1] > 0
        ir_s1 = irf(post, 12; method=:sign, check_func=chk_pos, seed=42, threaded=false)
        ir_s2 = irf(post, 12; method=:sign, check_func=chk_pos, seed=42, threaded=true)
        @test ir_s1.quantiles == ir_s2.quantiles
        @test ir_s1.point_estimate == ir_s2.point_estimate
        @test_throws ArgumentError irf(post, 12; method=:cholesky, bogus_kw=1)

        r_ar = SVARRestrictions(2; signs=[sign_restriction(1, 1, :positive)])
        fv_a1 = fevd(post, 12; method=:arias, restrictions=r_ar, n_rotations=10, seed=42)
        fv_a2 = fevd(post, 12; method=:arias, restrictions=r_ar, n_rotations=10, seed=42)
        @test fv_a1.quantiles == fv_a2.quantiles
        @test fv_a1.point_estimate == fv_a2.point_estimate
        @test_throws ArgumentError fevd(post, 12; method=:arias, restrictions=r_ar, bogus_kw=1)
    end

    # =========================================================================
    # B8 & H4: Weighted cumulative_irf, FAVAR panel IRFs, HD irf_horizon / SetID / AB boot
    # =========================================================================
    @testset "B8 & H4: ARRW importance weights, FAVAR panel IRFs, and HD fixes" begin
        rng = Xoshiro(33110)
        d3 = dgp_var(rng; A=0.4 * Matrix{Float64}(I, 3, 3), B0=Matrix{Float64}(I, 3, 3), T=120)
        m3 = estimate_var(d3.Y, 1)
        r_z = SVARRestrictions(3;
            zeros=[zero_restriction(1, 2; horizon=0)],
            signs=[sign_restriction(1, 1, :positive; horizons=0:2)])

        # B8: compute_Q(:arias) importance-resamples and :bootstrap_x_rotations works with :arias
        Q_a = MacroEconometricModels.compute_Q(m3, :arias; restrictions=r_z, horizon=4,
                                               n_draws=12, n_rotations=30, rng=Xoshiro(33111))
        @test norm(Q_a' * Q_a - I) < 1e-6
        ir_ar = irf(m3, 6; method=:arias, restrictions=r_z, n_draws=25, n_rotations=40, seed=77)
        w_ar = MacroEconometricModels._get_irf_weights(ir_ar)
        @test w_ar !== nothing && length(w_ar) == size(ir_ar._draws, 1)

        # B8: cumulative_irf uses stored _weights (non-uniform synthetic check)
        draws_w = zeros(Float64, 3, 2, 1, 1)
        draws_w[1, :, 1, 1] .= [1.0, 1.0]
        draws_w[2, :, 1, 1] .= [2.0, 2.0]
        draws_w[3, :, 1, 1] .= [10.0, 10.0]
        w_skew = [0.01, 0.01, 0.98]
        ir_w = MacroEconometricModels.ImpulseResponse{Float64}(
            fill(10.0, 2, 1, 1), fill(10.0, 2, 1, 1), fill(10.0, 2, 1, 1),
            2, ["y1"], ["s1"], :identified_set, draws_w, 0.68; _weights=w_skew)
        cum_w = cumulative_irf(ir_w)
        # Linear-CDF weighted quantiles of cumulated [2, 4, 20] with weights [0.01, 0.01, 0.98]:
        # q_0.16 = 4 + (0.14/0.98)*16 = 44/7 ≈ 6.2857 (vs unweighted 2.64), q_0.50 ≈ 11.8367 (vs 4.0)
        @test cum_w.ci_lower[2, 1, 1] ≈ 4.0 + (0.14 / 0.98) * 16.0 atol=1e-10
        @test cum_w.values[2, 1, 1] ≈ 4.0 + (0.48 / 0.98) * 16.0 atol=1e-10
        @test cum_w.ci_lower[2, 1, 1] > quantile([2.0, 4.0, 20.0], 0.16) + 3.0

        # B8: BayesianFAVAR panel IRF honors central=:mean, _weights, and _draw_indices
        X_f = dgp_dynamic_factors(Xoshiro(33112); A=[0.5 0.0; 0.0 0.4], N=10, T=80, idio_sd=0.3).X
        bf = estimate_favar(X_f, [1, 5], 2, 1; method=:bayesian, n_draws=25, burnin=15, seed=33113)
        r_fav = SVARRestrictions(4; signs=[sign_restriction(1, 1, :positive)])
        ir_pan_mean = irf(bf, 6; space=:panel, method=:arias, restrictions=r_fav,
                          n_rotations=10, central=:mean, seed=42)
        ir_pan_med = irf(bf, 6; space=:panel, method=:arias, restrictions=r_fav,
                         n_rotations=10, central=:median, seed=42)
        @test ir_pan_mean._weights !== nothing
        @test ir_pan_mean._draw_indices !== nothing
        @test all(1 .<= ir_pan_mean._draw_indices .<= size(bf.loadings_draws, 1))
        @test !(ir_pan_mean.point_estimate ≈ ir_pan_med.point_estimate)

        # H4: historical_decomposition dedicated irf_horizon + BayesianSetIdentifiedSVAR + SVARModel bootstrap
        hd_short = historical_decomposition(m3, 3; method=:arias, restrictions=r_z,
                                            irf_horizon=5, n_draws=10, n_rotations=30, seed=51)
        @test hd_short.T_eff == 3

        post3 = estimate_bvar(d3.Y, 1; n_draws=20, sampler=:direct, rng=Xoshiro(33114))
        bset = identify_arias_bayesian(post3, r_z, 5; n_rotations=25, seed=52)
        bhd_set = historical_decomposition(bset, 12)
        @test bhd_set isa BayesianHistoricalDecomposition{Float64}
        @test bhd_set.T_eff == 12
        @test verify_decomposition(bhd_set; tol=1e-4)

        pat_rec = recursive_pattern(3)
        svar_ab = estimate_svar(m3, pat_rec)
        bhd_ab = historical_decomposition(svar_ab, 15; ci_method=:bootstrap, n_boot=12, seed=53)
        @test bhd_ab isa BayesianHistoricalDecomposition{Float64}
        @test bhd_ab.T_eff == 15 && bhd_ab.method === :ab
        @test verify_decomposition(bhd_ab; tol=1e-6)
    end

    # =========================================================================
    # A22, D6, D7, H4 (SDFM) & G6/H3/I8 (Nowcast)
    # =========================================================================
    @testset "A22 QFAVAR baseline_tau, D6/D7 Factors, H4 SDFM HD & G6/H3/I8 Nowcast" begin
        # A22: QFAVAR analytical bands contain values at h = 0 when tau_profile != baseline_tau
        X_q = dgp_dynamic_factors(Xoshiro(33115); A=[0.5 0.0; 0.0 0.4], N=8, T=120, idio_sd=0.3).X
        qf = estimate_qfavar(X_q, [1], 1, 1, [0.15, 0.50, 0.85]; seed=33116)
        qir = irf(qf, 4; space=:panel, tau_profile=0.15, baseline_tau=0.50,
                  method=:analytical, ci_method=:bootstrap, n_boot=25, conf_level=0.90, seed=33117)
        @test all(isfinite, qir.values) && all(isfinite, qir.ci_lower) && all(isfinite, qir.ci_upper)
        @test all(qir.ci_lower[1, :, :] .<= qir.values[1, :, :] .+ 1e-6)
        @test all(qir.values[1, :, :] .<= qir.ci_upper[1, :, :] .+ 1e-6)

        # D6: DynamicFactorModel dof subtracts r^2 rotational gauge & adds r intercepts if !standardized
        dfm_std = estimate_dynamic_factors(X_q, 2, 1; standardize=true)
        dfm_raw = estimate_dynamic_factors(X_q, 2, 1; standardize=false)
        @test dof(dfm_std) == 8 * 2 + 2^2 * 1 + div(2 * 3, 2) + 8 - 2^2
        @test dof(dfm_raw) == dof(dfm_std) + 2

        # D7: select_factors(method=:bai_ng) selects r = 0 on pure white noise
        rng = Xoshiro(33118)
        X_wn = randn(rng, 120, 25)
        ic_wn = select_factors(X_wn, 5; method=:bai_ng)
        @test ic_wn.r_IC1 == 0 && ic_wn.r_IC2 == 0 && ic_wn.r_IC3 == 0

        # G1: bai_ng_q and amengual_watson_q reject underdetermined factor VARs
        @test_throws ArgumentError bai_ng_q(X_q[1:10, :], 4; p=3)
        @test_throws ArgumentError amengual_watson_q(X_q[1:10, :], 4; p=3)

        # H4: historical_decomposition(::StructuralDFM, horizon) slices most recent window
        sdfm = estimate_structural_dfm(X_q, 2; r=2, identification=:cholesky, p=1, H=10, standardize=false)
        hd_full = historical_decomposition(sdfm)
        hd_tail = historical_decomposition(sdfm, 20)
        @test hd_tail.T_eff == 20
        @test hd_tail.actual ≈ hd_full.actual[(end - 19):end, :] atol=1e-10
        @test hd_tail.contributions ≈ hd_full.contributions[(end - 19):end, :, :] atol=1e-10
        @test verify_decomposition(hd_tail; tol=1e-8)

        # G6, H3 & I8: Nowcast validations, diffuse alpha==0 fallback, NowcastBridge target_var, news
        Y_nc = copy(X_q[1:60, 1:4])
        for t in 1:60
            t % 3 != 0 && (Y_nc[t, 4] = NaN)
        end
        @test_throws ArgumentError estimate_nowcast_bvar(Y_nc[1:5, :], 3, 1; lags=5)
        @test_throws ArgumentError estimate_nowcast_bvar(Y_nc, 0, 4; lags=2)
        @test_throws ArgumentError estimate_nowcast_bvar(Y_nc, 3, 1; lags=2, alpha0=0.0)
        @test_throws ArgumentError estimate_nowcast_bvar(Y_nc, 3, 1; lags=2, miu0=-1.0)
        Y_inf = copy(Y_nc); Y_inf[2, 1] = Inf
        @test_throws ArgumentError estimate_nowcast_bvar(Y_inf, 3, 1; lags=2)
        @test_throws ArgumentError estimate_nowcast_dfm(Y_inf, 3, 1; r=1, p=1)
        @test_throws ArgumentError estimate_nowcast_bridge(Y_inf, 3, 1)

        # _bvar_dummy_obs with alpha == 0 stays full-rank on the intercept column
        _, X_d0 = MacroEconometricModels._bvar_dummy_obs(
            Y_nc[1:2, :], 2, ones(4), 0.2, 1.0, 1.0, 0.0)
        @test rank(X_d0) == size(X_d0, 2)

        # NowcastBridge rejects target_var != N instead of mislabeling column N
        mb = estimate_nowcast_bridge(Y_nc, 3, 1)
        @test nowcast(mb).target_index == 4
        @test nowcast(mb; target_var=4).target_index == 4
        @test_throws ArgumentError nowcast(mb; target_var=1)
        @test_throws ArgumentError nowcast(mb; target_var=5)

        # I8: nowcast_news matches decomposition identity cleanly
        m_dfm = estimate_nowcast_dfm(Y_nc, 3, 1; r=1, p=1, max_iter=15, tol=1e-3)
        Y_old = copy(Y_nc); Y_old[58:60, 1:3] .= NaN
        nw = nowcast_news(m_dfm, Y_old, Y_nc, 60; target_var=4)
        @test nw.new_nowcast - nw.old_nowcast ≈ sum(nw.impact_news) + nw.impact_revision + nw.impact_reestimation atol=1e-8
    end
end
