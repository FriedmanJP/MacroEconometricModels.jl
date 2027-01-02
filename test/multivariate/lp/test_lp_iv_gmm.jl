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

@testset "Local Projections — LP-IV, Hansen J & LP-GMM" begin
    M = MacroEconometricModels

    # ── Shared read-only fixtures ────────────────────────────────────────────
    d_iv_med = let rng = Xoshiro(5101)
        dgp_lp_iv(rng; T=300)
    end
    d_iv_long = let rng = Xoshiro(5102)
        dgp_lp_iv(rng; T=1500)
    end
    A_gmm = [0.5 0.1; 0.2 0.4]
    B0_gmm = [1.0 0.0; 0.35 0.9]
    Y_gmm = let rng = Xoshiro(5103)
        dgp_var(rng; A=A_gmm, B0=B0_gmm, c=[3.0, -1.5], T=1200).Y
    end
    Y_tiny = let rng = Xoshiro(5104)
        dgp_var(rng; A=[0.5 0.0; 0.2 0.4], B0=[1.0 0.0; 0.3 0.8], T=90).Y
    end

    # =========================================================================
    # Pillar 1: LP-IV Oracle Recovery, OLS=2SLS Identity & HAC First-Stage F
    # =========================================================================
    @testset "1. LP-IV recovery (Stock & Watson 2018), OLS = 2SLS & HAC first-stage F" begin
        m_long = estimate_lp_iv(d_iv_long.Y, 1, d_iv_long.Z, 4; lags=2)
        r_long = irf(m_long)
        @test m_long isa LPIVModel{Float64}
        @test r_long isa LPImpulseResponse{Float64}
        @test length(m_long.first_stage_F) == 5
        @test isapprox([r_long.values[h + 1, 2] for h in 0:2], [1.0 * 0.5^h for h in 0:2]; atol=0.18)

        # Exact algebraic identity: when Z = Y[:, shock_var], 2SLS == OLS!
        Z_exog = reshape(Y_tiny[:, 1], :, 1)
        m_iv_id = estimate_lp_iv(Y_tiny, 1, Z_exog, 4; lags=2, cov_type=:white)
        m_ols_id = estimate_lp(Y_tiny, 1, 4; lags=2, cov_type=:white)
        for h in 0:4
            @test isapprox(m_iv_id.B[h + 1], m_ols_id.B[h + 1]; atol=1e-10)
            @test isapprox(m_iv_id.vcov[h + 1], m_ols_id.vcov[h + 1]; rtol=1e-8)
        end

        # test_weak_instruments on both model and raw F-vector
        wk = test_weak_instruments(m_long; threshold=10.0)
        @test wk.passes_threshold == true
        @test wk.min_F > 100
        wk_v = test_weak_instruments([5.0, 15.0, 2.0]; threshold=10.0)
        @test wk_v.weak_horizons == [1, 3] && !wk_v.passes_threshold

        # Weak-instrument median F < 10
        maxFs = map(5110:5116) do s
            dd = dgp_lp_iv(Xoshiro(s); T=180, pi1=0.1)
            mm = M._suppress_warnings() do
                estimate_lp_iv(dd.Y, 1, dd.Z, 3; lags=2)
            end
            maximum(test_weak_instruments(mm; threshold=10.0).F_stats)
        end
        @test median(maxFs) < 10.0

        # Direct first_stage_regression check (#35)
        let rng = Xoshiro(35035)
            endog = randn(rng, 100); Zt = randn(rng, 100, 1); ctrl = randn(rng, 100, 3)
            fs0 = M.first_stage_regression(endog, Zt, ctrl; h=0)
            fs5 = M.first_stage_regression(endog, Zt, ctrl; h=5)
            @test isfinite(fs0.F_stat) && fs0.F_stat > 0 && fs0.F_stat < 10
            @test isfinite(fs5.F_stat) && fs5.F_stat > 0 && fs5.F_stat < 10
        end
    end

    # =========================================================================
    # Pillar 1 & 4: MV2-H08 HAC/Heteroskedastic Hansen J Exact Check + MC Size/Power
    # =========================================================================
    @testset "2. MV2-H08: HAC-robust Hansen J exactness & compact MC size/power" begin
        # Exact single-equation & multi-equation Hansen J verification
        let rng = Xoshiro(77777)
            T_s = 300
            Z2 = randn(rng, T_s, 2)
            x_s = 0.6 .* Z2[:, 1] .+ 0.5 .* Z2[:, 2] .+ 0.4 .* randn(rng, T_s)
            Y_s = zeros(T_s, 3)
            Y_s[:, 1] = x_s
            for t in 2:T_s
                Y_s[t, 2] = 0.4 * Y_s[t - 1, 2] + 0.5 * x_s[t] + randn(rng)
                Y_s[t, 3] = 0.3 * Y_s[t - 1, 3] - 0.4 * x_s[t] + randn(rng)
            end
            m_ov = estimate_lp_iv(Y_s, 1, Z2, 3; lags=1)
            @test M.n_instruments(m_ov) == 2

            # At h = 0, own-shock eq 1 is degenerate -> 2 active equations -> df = 2 * (2 - 1) = 2
            sj0 = test_sargan(m_ov, 0)
            @test sj0.valid == true
            @test sj0.df == 2
            @test length(sj0.per_equation) == 2
            @test isapprox(sj0.p_value, ccdf(Chisq(sj0.df), sj0.J_stat); atol=1e-12)

            # Single-response query matches per_equation entry identically (df = 1)
            sj0_eq2 = test_sargan(m_ov, 0; response=2)
            @test sj0_eq2.valid == true && sj0_eq2.df == 1
            @test isapprox(sj0_eq2.J_stat, sj0.per_equation[1].J_stat; atol=1e-12)

            # Just-identified (q = 1) returns valid == false
            m_just = estimate_lp_iv(Y_s, 1, reshape(Z2[:, 1], :, 1), 2; lags=1)
            @test test_sargan(m_just, 0).valid == false
        end

        # Pillar 4 Compact MC Null Size (R = 100) on 4 independent equations + 2 valid instruments
        # (Exact MV2-H08 counterexample where old mean(J_stats) gave 0/100 = 0.0% rejection!)
        rej_h0_0 = let rng = Xoshiro(5201)
            count(1:100) do _
                T_mc = 250
                Z = randn(rng, T_mc, 2)
                x = 0.8 .* Z[:, 1] .+ 0.8 .* Z[:, 2] .+ randn(rng, T_mc)
                Y = hcat(x, randn(rng, T_mc, 4))
                m = estimate_lp_iv(Y, 1, Z, 1; lags=1)
                test_sargan(m, 0).p_value < 0.05
            end / 100
        end
        @test 0.01 <= rej_h0_0 <= 0.14

        # Pillar 4 Compact MC Null Size at h = 1 with MA(1) serially correlated errors & AR(1) Z
        rej_h0_1 = let rng = Xoshiro(5202)
            count(1:100) do _
                T_mc = 260
                Z = zeros(T_mc, 2)
                for t in 2:T_mc
                    Z[t, :] = 0.5 .* Z[t - 1, :] .+ randn(rng, 2)
                end
                x = 0.8 .* Z[:, 1] .+ 0.8 .* Z[:, 2] .+ randn(rng, T_mc)
                y2 = zeros(T_mc)
                for t in 2:T_mc
                    y2[t] = 0.5 * y2[t - 1] + 0.6 * x[t] + randn(rng)
                end
                Y = hcat(x, y2)
                m = estimate_lp_iv(Y, 1, Z, 2; lags=1)
                test_sargan(m, 1; response=2).p_value < 0.05
            end / 100
        end
        @test 0.01 <= rej_h0_1 <= 0.15

        # Pillar 4 Compact MC Power (R = 60) under invalid second instrument (direct effect on y2)
        rej_h1 = let rng = Xoshiro(5203)
            count(1:60) do _
                T_mc = 250
                Z = randn(rng, T_mc, 2)
                x = 0.8 .* Z[:, 1] .+ 0.8 .* Z[:, 2] .+ randn(rng, T_mc)
                y2 = 0.5 .* x .+ 0.6 .* Z[:, 2] .+ randn(rng, T_mc)
                Y = hcat(x, y2, randn(rng, T_mc, 2))
                m = estimate_lp_iv(Y, 1, Z, 1; lags=1)
                test_sargan(m, 0).p_value < 0.05
            end / 60
        end
        @test rej_h1 >= 0.85
    end

    # =========================================================================
    # Pillar 1 & 2: MV2-C09 LP-GMM with Distinct response_var & HAC Bandwidth
    # =========================================================================
    @testset "3. MV2-C09: LP-GMM multi-response IRF recovery, moments & scale equivariance" begin
        # Cross-variable response_var = 2 != shock_var = 1 recovers true VAR IRF at h = 0..4
        mods_r2 = estimate_lp_gmm(Y_gmm, 1, 4; response_var=2, lags=1, weighting=:two_step)
        mods_r2_id = estimate_lp_gmm(Y_gmm, 1, 4; response_var=2, lags=1, weighting=:identity)
        truth_gmm = true_var_irf(A_gmm, B0_gmm, 5)

        @test length(mods_r2) == 5
        for h in 0:4
            @test mods_r2[h + 1] isa GMMModel{Float64}
            @test mods_r2[h + 1].converged
            @test isapprox(mods_r2[h + 1].theta[2], truth_gmm[h + 1, 2, 1]; atol=0.10)
            @test isapprox(mods_r2[h + 1].theta[2], mods_r2_id[h + 1].theta[2]; atol=1e-4)
            # Non-degenerate covariance at EVERY horizon including h = 0!
            @test all(diag(mods_r2[h + 1].vcov) .> 1e-6)
        end

        # Point estimates match estimate_lp(Y_gmm, 1, 4; response_vars=[2], lags=1) to machine precision
        lp_ref = estimate_lp(Y_gmm, 1, 4; response_vars=[2], lags=1)
        for h in 0:4
            @test isapprox(mods_r2[h + 1].theta, lp_ref.B[h + 1][:, 1]; atol=1e-5)
        end

        # Own-shock default response_var = shock_var handles degenerate h = 0 cleanly
        mods_r1 = estimate_lp_gmm(Y_gmm, 1, 3; lags=1, weighting=:two_step)
        @test isapprox(mods_r1[1].theta[2], 1.0; atol=1e-8)
        @test all(isfinite, mods_r1[1].vcov)
        for h in 1:3
            @test isapprox(mods_r1[h + 1].theta[2], truth_gmm[h + 1, 1, 1]; atol=0.10)
        end

        # Direct lp_gmm_moments check for response_var = 2 against hand-stacked row
        th_test = [0.1, 0.5, -0.2, 0.3]
        M2 = lp_gmm_moments(Y_gmm, 1, 2, th_test, 1; response_var=2)
        @test size(M2) == (size(Y_gmm, 1) - 3, 4)
        x_row1 = [1.0, Y_gmm[2, 1], Y_gmm[1, 1], Y_gmm[1, 2]]
        @test isapprox(vec(M2[1, :]), x_row1 .* (Y_gmm[4, 2] - dot(x_row1, th_test)); atol=1e-12)

        # Scale equivariance: scaling Y -> 100Y leaves slopes invariant and scales intercept by 100x
        mods_100 = estimate_lp_gmm(100.0 .* Y_tiny, 1, 2; response_var=2, lags=1)
        mods_1 = estimate_lp_gmm(Y_tiny, 1, 2; response_var=2, lags=1)
        @test isapprox(mods_100[2].theta[1], 100.0 * mods_1[2].theta[1]; rtol=1e-4)
        @test isapprox(mods_100[2].theta[2:end], mods_1[2].theta[2:end]; rtol=1e-4)

        # HAC vs non-HAC alters vcov at h >= 1
        mods_nohac = estimate_lp_gmm(Y_tiny, 1, 3; response_var=2, lags=1, hac=false)
        mods_hac = estimate_lp_gmm(Y_tiny, 1, 3; response_var=2, lags=1, hac=true)
        @test !isapprox(mods_hac[3].vcov, mods_nohac[3].vcov; rtol=1e-3)
    end

    # =========================================================================
    # Pillar 2, 5 & 6: Scale Invariance, Cov-Types, StatsAPI & Validation Sweep
    # =========================================================================
    @testset "4. Scale invariance, cov_type labels (L-01), StatsAPI & validation (MV2-M09)" begin
        # Scale invariance of LP-IV F-stat and Hansen J under Y -> 50Y, Z -> 10Z
        let rng = Xoshiro(5401)
            T_sc = 160
            Z_sc = randn(rng, T_sc, 2)
            x_sc = 0.7 .* Z_sc[:, 1] .+ 0.5 .* Z_sc[:, 2] .+ 0.4 .* randn(rng, T_sc)
            Y_sc = hcat(x_sc, 0.8 .* x_sc .+ randn(rng, T_sc))
            m1 = estimate_lp_iv(Y_sc, 1, Z_sc, 3; lags=1)
            m2 = estimate_lp_iv(50.0 .* Y_sc, 1, 10.0 .* Z_sc, 3; lags=1)
            @test isapprox(m1.first_stage_F, m2.first_stage_F; rtol=1e-6)
            @test isapprox(test_sargan(m1, 0).J_stat, test_sargan(m2, 0).J_stat; rtol=1e-6)
            @test isapprox(irf(m1).values, irf(m2).values; rtol=1e-6)

            # L-01: cov_type labels honored for :newey_west, :white, :driscoll_kraay
            m_wh = estimate_lp_iv(Y_sc, 1, Z_sc, 3; lags=1, cov_type=:white)
            m_dk = estimate_lp_iv(Y_sc, 1, Z_sc, 3; lags=1, cov_type=:driscoll_kraay, bandwidth=3)
            @test irf(m1).cov_type == :newey_west
            @test irf(m_wh).cov_type == :white
            @test irf(m_dk).cov_type == :driscoll_kraay
            @test !isapprox(irf(m1).se, irf(m_wh).se; rtol=1e-4)

            # StatsAPI & predict + residuals == Y_h
            @test coef(m1) == m1.B && coef(m1, 0) == m1.B[1]
            @test residuals(m1) == m1.residuals && residuals(m1, 0) == m1.residuals[1]
            @test vcov(m1) == m1.vcov && nobs(m1) == T_sc && islinear(m1) == true
            for h in 0:3
                t_end = T_sc - h
                t_start = t_end - m1.T_eff[h + 1] + 1
                Y_h = M.build_response_matrix(m1.Y, h, t_start, t_end, m1.response_vars)
                @test isapprox(predict(m1, h) + residuals(m1, h), Y_h; atol=1e-10)
            end

            # MV2-M09: NaN/Inf validation & argument error sweep
            Y_nan = copy(Y_sc); Y_nan[4, 1] = NaN
            Z_inf = copy(Z_sc); Z_inf[3, 1] = Inf
            @test_throws DataValidationError estimate_lp_iv(Y_nan, 1, Z_sc, 2; lags=1)
            @test_throws DataValidationError estimate_lp_iv(Y_sc, 1, Z_inf, 2; lags=1)
            @test_throws DimensionMismatch estimate_lp_iv(Y_sc, 1, Z_sc[1:10, :], 2; lags=1)
            @test_throws ArgumentError estimate_lp_iv(Y_sc, 5, Z_sc, 2; lags=1)
            @test_throws ArgumentError estimate_lp_iv(Y_sc, 1, Z_sc, -1; lags=1)
            @test_throws ArgumentError estimate_lp_iv(Y_sc, 1, Z_sc, 2; lags=-1)
            @test_throws ArgumentError test_sargan(m1, -1)
            @test_throws ArgumentError test_sargan(m1, 9)
            @test_throws ArgumentError test_sargan(m1, 0; response=9)

            @test_throws DataValidationError estimate_lp_gmm(Y_nan, 1, 2; response_var=2, lags=1)
            @test_throws ArgumentError estimate_lp_gmm(Y_sc, 1, 2; response_var=9, lags=1)
            @test_throws ArgumentError estimate_lp_gmm(Y_sc, 1, -1; lags=1)
            @test_throws DimensionMismatch lp_gmm_moments(Y_sc, 1, 1, zeros(2), 1)
        end
    end

    # =========================================================================
    # Pillar 1, 2 & 6: Stock & Yogo (2005) + Montiel Olea & Pflueger (2013) (#1182)
    # =========================================================================
    @testset "5. test_weak_instruments: Stock-Yogo (2005) tables & MOP effective F (#1182)" begin
        # Exact Stock & Yogo (2005) Table 5.1 (maximal relative 2SLS bias) lookups
        sy_b_1_3 = M._stock_yogo_bias_cv(1, 3)
        @test sy_b_1_3 == Dict(5 => 13.91, 10 => 9.08, 20 => 6.46, 30 => 5.39)
        @test M._stock_yogo_bias_cv(1, 30) == Dict(5 => 21.42, 10 => 11.32, 20 => 6.09, 30 => 4.29)
        @test M._stock_yogo_bias_cv(2, 4) == Dict(5 => 11.04, 10 => 7.56, 20 => 5.57, 30 => 4.73)
        @test M._stock_yogo_bias_cv(3, 5) == Dict(5 => 9.53, 10 => 6.61, 20 => 4.99, 30 => 4.30)
        @test M._stock_yogo_bias_cv(1, 1) === nothing
        @test M._stock_yogo_bias_cv(1, 2) === nothing
        @test M._stock_yogo_bias_cv(1, 31) === nothing
        @test M._stock_yogo_bias_cv(4, 10) === nothing

        # Exact Stock & Yogo (2005) Table 5.2 (maximal 5% Wald size distortion) lookups
        sy_s_1_1 = M._stock_yogo_size_cv(1, 1)
        @test sy_s_1_1 == Dict(10 => 16.38, 15 => 8.96, 20 => 6.66, 25 => 5.53)
        @test M._stock_yogo_size_cv(1, 2) == Dict(10 => 19.93, 15 => 11.59, 20 => 8.75, 25 => 7.25)
        @test M._stock_yogo_size_cv(1, 10) == Dict(10 => 38.54, 15 => 20.88, 20 => 14.78, 25 => 11.65)
        @test M._stock_yogo_size_cv(2, 2) == Dict(10 => 7.03, 15 => 4.58, 20 => 3.95, 25 => 3.63)
        @test M._stock_yogo_size_cv(3, 5) === nothing
        @test M._stock_yogo_size_cv(1, 31) === nothing

        # Raw F_stats vector mode: separation between Staiger-Stock (10.0) and Stock-Yogo (16.38)
        wk_ss = test_weak_instruments([12.0, 20.0]; threshold=10.0, n_endog=1, n_instruments=1, cv_type=:staiger_stock)
        @test wk_ss.passes_threshold == true
        @test wk_ss.threshold == 10.0
        @test wk_ss.cv_source == :staiger_stock
        @test wk_ss.stock_yogo_bias_cv === nothing
        @test wk_ss.stock_yogo_size_cv == sy_s_1_1
        @test wk_ss.effective_F === nothing
        @test isapprox(wk_ss.mop_cv_10pct, 23.109; atol=0.01)

        wk_sy = test_weak_instruments([12.0, 20.0]; n_endog=1, n_instruments=1, cv_type=:stock_yogo_size)
        @test wk_sy.passes_threshold == false
        @test wk_sy.weak_horizons == [1]
        @test wk_sy.threshold == 16.38
        @test wk_sy.cv_source == :stock_yogo_size

        wk_sy15 = test_weak_instruments([12.0, 20.0]; n_endog=1, n_instruments=1, cv_type=:stock_yogo_size, max_size=0.15)
        @test wk_sy15.passes_threshold == true
        @test wk_sy15.threshold == 8.96

        wk_bias = test_weak_instruments([10.0, 15.0]; n_endog=1, n_instruments=3, cv_type=:stock_yogo_bias, max_bias=0.05)
        @test wk_bias.threshold == 13.91
        @test wk_bias.weak_horizons == [1]
        @test wk_bias.cv_source == :stock_yogo_bias

        # Undefined bias CV (K2=1) falls back cleanly to explicit threshold with :staiger_stock
        wk_fb = test_weak_instruments([12.0]; n_endog=1, n_instruments=1, cv_type=:stock_yogo_bias, threshold=10.0)
        @test wk_fb.cv_source == :staiger_stock
        @test wk_fb.threshold == 10.0

        # LPIVModel mode with K2 == 1: effective_F matches robust first-stage F and mop_f_effective
        m_iv = estimate_lp_iv(d_iv_med.Y, 1, d_iv_med.Z, 3; lags=2)
        wk_m = test_weak_instruments(m_iv)
        @test wk_m.cv_source == :stock_yogo_size
        @test wk_m.threshold == 16.38
        @test wk_m.stock_yogo_bias_cv === nothing
        @test wk_m.stock_yogo_size_cv == sy_s_1_1
        # Explicit threshold without cv_type MUST honor threshold under :staiger_stock
        wk_m_th = test_weak_instruments(m_iv; threshold=25.0)
        @test wk_m_th.cv_source == :staiger_stock
        @test wk_m_th.threshold == 25.0
        # Explicit fallback threshold when :stock_yogo_bias is undefined (K2=1)
        wk_m_fb = test_weak_instruments(m_iv; cv_type=:stock_yogo_bias, threshold=15.0)
        @test wk_m_fb.cv_source == :staiger_stock
        @test wk_m_fb.threshold == 15.0
        @test length(wk_m.effective_F) == 4
        @test length(wk_m.mop_cv_10pct) == 4
        for h in 0:3
            @test isapprox(wk_m.effective_F[h + 1], wk_m.F_stats[h + 1]; rtol=1e-6)
            @test isapprox(wk_m.mop_cv_10pct[h + 1], 23.109; atol=0.01)
        end
        @test isapprox(wk_m.effective_F[1], montiel_olea_pflueger_f(m_iv).f_effective; rtol=1e-8)

        # Scale invariance of effective_F and mop_cv_10pct under Y -> 50Y, Z -> 10Z
        m_iv_sc = estimate_lp_iv(50.0 .* d_iv_med.Y, 1, 10.0 .* d_iv_med.Z, 3; lags=2)
        wk_m_sc = test_weak_instruments(m_iv_sc; cv_type=:mop_effective)
        @test wk_m_sc.cv_source == :mop_effective
        @test isapprox(wk_m_sc.effective_F, wk_m.effective_F; rtol=1e-6)
        @test isapprox(wk_m_sc.mop_cv_10pct, wk_m.mop_cv_10pct; rtol=1e-8)

        # Multi-instrument K_eff exact reduction (homoskedastic -> q; skewed spectrum -> < q)
        k_hom = M._mop_effective_df(2.5 .* Matrix{Float64}(I, 3, 3), 3; tau=0.10)
        @test isapprox(k_hom, 3.0; atol=1e-12)
        @test isapprox(M._mop_simplified_cv(k_hom; tau=0.10, alpha=0.05), 17.669; atol=0.02)
        k_het = M._mop_effective_df(Diagonal([10.0, 0.5, 0.2]), 3; tau=0.10)
        @test 1.0 < k_het < 3.0
        @test M._mop_simplified_cv(k_het; tau=0.10, alpha=0.05) > 17.669

        # Validation error sweep
        @test_throws ArgumentError test_weak_instruments(m_iv; cv_type=:banana)
        @test_throws ArgumentError test_weak_instruments(m_iv; max_bias=0.17)
        @test_throws ArgumentError test_weak_instruments(m_iv; max_size=0.07)
        @test_throws ArgumentError test_weak_instruments(Float64[])
        @test_throws ArgumentError test_weak_instruments([15.0]; n_endog=0)
        @test_throws ArgumentError test_weak_instruments([15.0]; n_instruments=0)
        @test_throws ArgumentError test_weak_instruments([15.0]; n_endog=2, cv_type=:mop_effective)
    end
end
