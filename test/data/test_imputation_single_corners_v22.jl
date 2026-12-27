# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using LinearAlgebra
using Statistics
using Random
using Random: Xoshiro
using Dates

@testset "Single Imputation Corners & Helpers v2.2 (#1125)" begin

    # =========================================================================
    # 1. DFM tcode forward/invert & second-difference LS anchor reconstruction
    # =========================================================================
    @testset "DFM tcode forward/invert & d2 LS reconstruction" begin
        T_tc = 16
        t_grid = Float64.(1:T_tc)
        x1 = 10.0 .+ 0.5 .* t_grid
        x2 = 20.0 .+ 1.2 .* t_grid
        x3 = 5.0 .+ 0.3 .* t_grid .+ 0.15 .* t_grid .^ 2
        x4 = exp.(2.0 .+ 0.04 .* t_grid)
        x5 = exp.(3.0 .+ 0.06 .* t_grid)
        x6 = exp.(1.5 .+ 0.03 .* t_grid .+ 0.004 .* t_grid .^ 2)
        x7 = 100.0 .+ 2.0 .* t_grid
        X_clean = hcat(x1, x2, x3, x4, x5, x6, x7)
        tcodes = [1, 2, 3, 4, 5, 6, 7]

        Y_tr, eff = MacroEconometricModels._imp_dfm_tcode_forward(X_clean, tcodes, collect(1:T_tc))
        @test eff == [1, 2, 3, 4, 5, 6, 2]
        @test Y_tr[:, 1] == x1
        @test isnan(Y_tr[1, 2]) && isapprox(Y_tr[2:end, 2], diff(x2); atol=1e-12)
        @test all(isnan, Y_tr[1:2, 3]) && isapprox(Y_tr[3:end, 3], fill(0.3, T_tc - 2); atol=1e-11)
        @test Y_tr[:, 4] ≈ log.(x4) atol=1e-12
        @test isnan(Y_tr[1, 5]) && isapprox(Y_tr[2:end, 5], diff(log.(x5)); atol=1e-12)
        @test all(isnan, Y_tr[1:2, 6]) && isapprox(Y_tr[3:end, 6], fill(0.008, T_tc - 2); atol=1e-11)
        @test isnan(Y_tr[1, 7]) && isapprox(Y_tr[2:end, 7], diff(x7); atol=1e-12)

        # Exact round-trip inversion with leading, multi-step interior & trailing gaps
        X_gap = copy(X_clean)
        gap_rows = [1, 7, 8, T_tc]
        for j in 1:7
            X_gap[gap_rows, j] .= NaN
        end
        X_inv = MacroEconometricModels._imp_dfm_tcode_invert(X_gap, Y_tr, eff)
        obs_m = isfinite.(X_gap)
        @test X_inv[obs_m] == X_gap[obs_m]
        @test maximum(abs.(X_inv[gap_rows, [1, 2, 3, 7]] .- X_clean[gap_rows, [1, 2, 3, 7]])) < 1e-6
        @test maximum(abs.(X_inv[gap_rows, [4, 5, 6]] .- X_clean[gap_rows, [4, 5, 6]]) ./ X_clean[gap_rows, [4, 5, 6]]) < 1e-5

        # Non-positive downgrade (4->1, 5->2, 6->3), all-NaN col & irregular time_index
        X_neg = hcat([-1.0, 2.0, 3.0, 4.0, 5.0],
                     [0.0, 2.0, 4.0, 6.0, 8.0],
                     [-2.0, 1.0, 6.0, 13.0, 22.0],
                     fill(NaN, 5))
        Y_neg, eff_neg = MacroEconometricModels._imp_dfm_tcode_forward(X_neg, [4, 5, 6, 3], [1, 2, 4, 5, 6])
        @test eff_neg == [1, 2, 3, 3]
        @test all(isfinite, Y_neg[:, 1])
        @test isnan(Y_neg[3, 2]) && isapprox(Y_neg[4, 2], 2.0; atol=1e-12)
        @test isnan(Y_neg[3, 3]) && isnan(Y_neg[4, 3]) && isapprox(Y_neg[5, 3], 2.0; atol=1e-12)
        @test all(isnan, Y_neg[:, 4])

        # _imp_reconstruct_d2_ls! corners: no-missing, n_obs < 2, n < 3, eq == 0
        z_full = [1.0, 4.0, 9.0, 16.0]
        MacroEconometricModels._imp_reconstruct_d2_ls!(z_full, [NaN, NaN, 2.0, 2.0], fill(true, 4))
        @test z_full == [1.0, 4.0, 9.0, 16.0]

        z_one = [NaN, 7.0, NaN, NaN]
        MacroEconometricModels._imp_reconstruct_d2_ls!(z_one, [NaN, NaN, 0.0, 0.0], [false, true, false, false])
        @test z_one == fill(7.0, 4)

        z_short = [10.0, NaN]
        MacroEconometricModels._imp_reconstruct_d2_ls!(z_short, [NaN, NaN], [true, false])
        @test z_short == [10.0, 10.0]

        z_noeq = [1.0, NaN, 5.0, 9.0]
        MacroEconometricModels._imp_reconstruct_d2_ls!(z_noeq, fill(NaN, 4), [true, false, true, true])
        @test isnan(z_noeq[2]) && z_noeq[[1, 3, 4]] == [1.0, 5.0, 9.0]

        # Direct exact quadratic recovery with multiple interior & edge gaps (>= 2 anchors)
        z_q_true = 2.0 .- 1.5 .* Float64.(1:12) .+ 0.5 .* Float64.(1:12) .^ 2
        z_q = copy(z_q_true)
        q_mask = fill(true, 12)
        for i in (1, 2, 6, 7, 12)
            z_q[i] = NaN
            q_mask[i] = false
        end
        d2_q = vcat([NaN, NaN], fill(1.0, 10))
        MacroEconometricModels._imp_reconstruct_d2_ls!(z_q, d2_q, q_mask)
        @test z_q[q_mask] == z_q_true[q_mask]
        @test maximum(abs.(z_q .- z_q_true)) < 1e-6

        # Leading-edge & interior bridge exactness for _imp_reconstruct_d1_bridge!
        z_d1_true = collect(10.0:3.0:37.0)
        z_d1 = copy(z_d1_true)
        d1_mask = fill(true, 10)
        for i in (1, 2, 5, 6, 10)
            z_d1[i] = NaN
            d1_mask[i] = false
        end
        MacroEconometricModels._imp_reconstruct_d1_bridge!(z_d1, vcat(NaN, fill(3.0, 9)), d1_mask)
        @test z_d1 ≈ z_d1_true atol=1e-12
    end

    # =========================================================================
    # 2. Family B: mixed-tcode DFM, const-diff fallback, EM-PCA, GDFM & FHLZ
    # =========================================================================
    @testset "Family B: mixed tcodes, fallbacks & internal corners" begin
        rng = Xoshiro(112511)
        T_m = 36
        t_m = Float64.(1:T_m)
        f_cyc = 0.08 .* sin.(2π .* t_m ./ 9.0) .+ 0.02 .* randn(rng, T_m)
        X_mix = hcat(
            10.0 .+ 1.0 .* f_cyc .+ 0.01 .* randn(rng, T_m),
            cumsum(0.4 .+ 0.8 .* f_cyc .+ 0.01 .* randn(rng, T_m)),
            cumsum(cumsum(0.05 .+ 0.4 .* f_cyc .+ 0.01 .* randn(rng, T_m))),
            exp.(3.0 .+ 0.5 .* f_cyc .+ 0.01 .* randn(rng, T_m)),
            exp.(2.5 .+ cumsum(0.02 .+ 0.2 .* f_cyc .+ 0.005 .* randn(rng, T_m))),
            exp.(2.0 .+ cumsum(cumsum(0.002 .+ 0.05 .* f_cyc .+ 0.002 .* randn(rng, T_m)))),
            50.0 .+ cumsum(0.5 .+ 0.6 .* f_cyc .+ 0.01 .* randn(rng, T_m)),
            20.0 .+ 1.2 .* f_cyc .+ 0.01 .* randn(rng, T_m),
        )
        X_mix_gap = copy(X_mix)
        for j in (2, 3, 5, 6, 7)
            X_mix_gap[1, j] = NaN
        end
        for j in 1:7
            X_mix_gap[18, j] = NaN
            X_mix_gap[T_m, j] = NaN
        end
        ts_mix = TimeSeriesData(X_mix_gap; varnames=["c$j" for j in 1:8],
                                tcode=[1, 2, 3, 4, 5, 6, 7, 1])
        res_mix = impute_data(ts_mix; method=:dfm, r=1, tcode_transform=true,
                              fill_edges=true, max_iter=25, return_result=true)
        @test all(isfinite, res_mix.data.data)
        @test all(res_mix.data.data[:, 4:6] .> 0.0)
        @test sum(res_mix.n_imputed) == 19
        @test sum(res_mix.n_remaining_nan) == 0
        obs_mix = isfinite.(X_mix_gap)
        @test res_mix.data.data[obs_mix] == X_mix_gap[obs_mix]

        # Constant-difference fallback in _imp_family_b (exact linear, quadratic & exp-quadratic)
        X_cd = hcat(10.0 .+ 2.0 .* t_m, 50.0 .+ 5.0 .* t_m)
        X_cd_g = copy(X_cd)
        X_cd_g[[1, 10, T_m], 1] .= NaN
        X_cd_g[[15, 16], 2] .= NaN
        imp_cd = impute_data(TimeSeriesData(X_cd_g; tcode=[2, 2]);
                             method=:dfm, tcode_transform=true, fill_edges=true)
        @test imp_cd.data ≈ X_cd atol=1e-10

        X_cq = hcat(1.0 .+ 0.5 .* t_m .^ 2, exp.(1.5 .+ 0.02 .* t_m .+ 0.003 .* t_m .^ 2))
        X_cq_g = copy(X_cq)
        X_cq_g[[1, 12, T_m], 1] .= NaN
        X_cq_g[[1, 14, T_m], 2] .= NaN
        imp_cq = impute_data(TimeSeriesData(X_cq_g; tcode=[3, 6]);
                             method=:dfm, tcode_transform=true, fill_edges=true)
        @test imp_cq.data[:, 1] ≈ X_cq[:, 1] atol=1e-6
        @test imp_cq.data[:, 2] ≈ X_cq[:, 2] rtol=1e-5

        # tcode_transform=true vs false sensitivity on trending tcode=5 series + non-positive downgrade
        f_tr = cumsum(0.8 .+ 0.2 .* randn(rng, 32))
        X_tr = hcat([exp.(3.5 .+ (0.8 + 0.1 * j) .* f_tr ./ 15.0 .+ 0.01 .* randn(rng, 32)) for j in 1:4]...)
        X_tr_g = copy(X_tr)
        X_tr_g[30:32, 1] .= NaN
        X_tr_g[16, 2] = NaN
        ts_tr = TimeSeriesData(X_tr_g; tcode=fill(5, 4))
        imp_tc_on = impute_data(ts_tr; method=:dfm, r=1, tcode_transform=true, fill_edges=true, max_iter=25)
        imp_tc_off = impute_data(ts_tr; method=:dfm, r=1, tcode_transform=false, fill_edges=true, max_iter=25)
        @test !(imp_tc_on.data[32, 1] ≈ imp_tc_off.data[32, 1])
        @test abs(imp_tc_on.data[32, 1] - X_tr[32, 1]) < abs(imp_tc_off.data[32, 1] - X_tr[32, 1])

        X_np = hcat([-2.0, 1.0, 3.0, NaN, 5.0, 7.0, 9.0, 11.0],
                    collect(10.0:1.0:17.0))
        imp_np = impute_data(TimeSeriesData(X_np; tcode=[4, 1]);
                             method=:dfm, r=1, tcode_transform=true, fill_edges=true, max_iter=20)
        @test all(isfinite, imp_np.data)

        # All-constant + all-NaN columns across Family B methods
        X_const = hcat([5.0, NaN, 5.0, 5.0, 5.0, 5.0], fill(NaN, 6))
        ts_const = TimeSeriesData(X_const)
        for meth in (:dfm, :em_pca, :gdfm, :fhlz)
            rc = impute_data(ts_const; method=meth, return_result=true)
            @test all(==(5.0), rc.data.data[:, 1])
            @test all(isnan, rc.data.data[:, 2])
            @test rc.converged && rc.iterations == 0
        end

        # Single active non-constant column (+ const col): :em_pca routes to Kalman, :gdfm/:fhlz throw
        X_one = hcat(collect(1.0:12.0), fill(3.0, 12))
        X_one[6, 1] = NaN
        X_one[2, 2] = NaN
        ts_one = TimeSeriesData(X_one)
        res_ep1 = impute_data(ts_one; method=:em_pca, fill_edges=true, return_result=true)
        @test res_ep1.data.data[6, 1] ≈ 6.0 atol=1e-5
        @test res_ep1.data.data[2, 2] == 3.0
        @test_throws DataValidationError impute_data(ts_one; method=:gdfm)
        @test_throws DataValidationError impute_data(ts_one; method=:fhlz)

        # :em_pca max_gap guard + :fhlz seed determinism + _imp_family_b unsupported error
        F_b = randn(rng, 24, 1)
        X_b = F_b * [1.0 1.5 -0.8 0.9]
        X_b_g = copy(X_b)
        X_b_g[1, 1] = NaN
        X_b_g[6:8, 2] .= NaN
        X_b_g[15, 3] = NaN
        res_ep_mg = impute_data(TimeSeriesData(X_b_g); method=:em_pca, max_gap=2,
                                fill_edges=false, return_result=true)
        @test isnan(res_ep_mg.data.data[1, 1])
        @test all(isnan, res_ep_mg.data.data[6:8, 2])
        @test res_ep_mg.data.data[15, 3] ≈ X_b[15, 3] atol=1e-7

        res_fhlz_a = impute_data(TimeSeriesData(X_b_g); method=:fhlz, r=1, bandwidth=3,
                                 p_max=1, n_perm=3, max_iter=5, tol=1e-3, seed=42, return_result=true)
        res_fhlz_b = impute_data(TimeSeriesData(X_b_g); method=:fhlz, r=1, bandwidth=3,
                                 p_max=1, n_perm=3, max_iter=5, tol=1e-3, seed=42, return_result=true)
        @test res_fhlz_a.data.data[res_fhlz_a.imputed_mask] == res_fhlz_b.data.data[res_fhlz_b.imputed_mask]
        res_gdfm_kw = impute_data(TimeSeriesData(X_b_g); method=:gdfm, r=1, bandwidth=3,
                                  n_lags_proj=1, max_iter=5, tol=1e-3, fill_edges=true, return_result=true)
        @test res_gdfm_kw.n_imputed == [1, 3, 1, 0]
        @test_throws ArgumentError MacroEconometricModels._imp_family_b(
            X_b_g, TimeSeriesData(X_b_g), :linear, nothing, false, Xoshiro(1), (;))

        # Direct _imp_em_pca_core corners (complete, all-const, max_rank==1 + const + all-NaN)
        out_c, cv_c, it_c = MacroEconometricModels._imp_em_pca_core(X_b, nothing)
        @test out_c == X_b && cv_c && it_c == 0
        out_k, cv_k, it_k = MacroEconometricModels._imp_em_pca_core(X_const, nothing)
        # All-const core fills missing cells with column μ from _imp_std_matrix (0.0 for all-NaN col;
        # outer impute_data preserves all-NaN columns separately).
        @test all(==(5.0), out_k[:, 1]) && all(==(0.0), out_k[:, 2]) && cv_k && it_k == 1
        X_r1 = hcat([1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                    [2.0, 4.0, NaN, 8.0, 10.0, 12.0],
                    [9.0, NaN, 9.0, 9.0, 9.0, 9.0],
                    fill(NaN, 6))
        out_r1, cv_r1, _ = MacroEconometricModels._imp_em_pca_core(X_r1, nothing)
        @test cv_r1 && isapprox(out_r1[3, 2], 6.0; atol=1e-6)
        @test out_r1[2, 3] == 9.0 && all(isnan, out_r1[:, 4])

        # Sparse tree where holdout validation cannot remove leaves cleanly
        X_sp = [1.0 2.0 3.0; 4.0 NaN NaN; 5.0 NaN NaN]
        out_sp, _, _ = MacroEconometricModels._imp_em_pca_core(X_sp, nothing)
        @test out_sp[isfinite.(X_sp)] == X_sp[isfinite.(X_sp)]
    end

    # =========================================================================
    # 3. Family A corners, Kalman ARIMA/BSM & :auto routing
    # =========================================================================
    @testset "Family A corners & :auto dispatch" begin
        # All-NaN univariate series across Family A methods
        ts_allnan = TimeSeriesData(fill(NaN, 6); varname="empty")
        for meth in (:locf, :linear, :pchip, :kalman_level, :kalman_trend, :kalman_bsm, :kalman_arima)
            res = impute_data(ts_allnan; method=meth, return_result=true)
            @test all(isnan, res.data.data)
            @test res.n_imputed == [0] && res.n_remaining_nan == [6]
        end

        # m == 1 (fill_edges=true vs false) & m == 2 across curve/Kalman methods
        ts_m1 = TimeSeriesData([NaN, 4.0, NaN, NaN])
        for meth in (:linear, :pchip, :akima, :cubic_spline, :kalman_level, :kalman_trend, :kalman_bsm, :kalman_arima)
            r_fe = impute_data(ts_m1; method=meth, fill_edges=true)
            r_ne = impute_data(ts_m1; method=meth, fill_edges=false)
            @test all(==(4.0), r_fe.data)
            @test r_ne.data[2, 1] == 4.0 && all(isnan, r_ne.data[[1, 3, 4], 1])
        end
        ts_m2 = TimeSeriesData([2.0, NaN, NaN, 8.0])
        for meth in (:pchip, :akima, :cubic_spline, :kalman_trend, :kalman_arima)
            @test impute_data(ts_m2; method=meth).data[:, 1] ≈ [2.0, 4.0, 6.0, 8.0] atol=1e-6
        end
        # m == 3 Akima delegates to PCHIP slopes
        ts_m3 = TimeSeriesData([0.0, NaN, 4.0, NaN, 12.0])
        @test impute_data(ts_m3; method=:akima).data == impute_data(ts_m3; method=:pchip).data

        # PCHIP extremum (d=0), both-endpoint sign-flip clamp (0) & steep endpoint clamp (3*δ)
        dp_ext = MacroEconometricModels._imp_pchip_slopes([1.0, 2.0, 3.0, 4.0], [0.0, 5.0, 0.0, 5.0])
        @test dp_ext[2] == 0.0 && dp_ext[3] == 0.0
        dp_flip = MacroEconometricModels._imp_pchip_slopes([1.0, 2.0, 3.0], [0.0, 1.0, 100.0])
        @test dp_flip[1] == 0.0
        dp_flip_r = MacroEconometricModels._imp_pchip_slopes([1.0, 2.0, 3.0], [100.0, 1.0, 0.0])
        @test dp_flip_r[3] == 0.0
        dp_clamp = MacroEconometricModels._imp_pchip_slopes([1.0, 2.0, 3.0], [0.0, 10.0, -50.0])
        @test dp_clamp[1] ≈ 30.0 atol=1e-12
        dp_clamp_r = MacroEconometricModels._imp_pchip_slopes([1.0, 2.0, 3.0], [-50.0, 10.0, 0.0])
        @test dp_clamp_r[3] ≈ -30.0 atol=1e-12
        # Akima flat segment (ws == 0.0) recovers constant interior value exactly
        ts_flat = TimeSeriesData([5.0, 5.0, 5.0, NaN, 5.0, 5.0, 5.0])
        @test impute_data(ts_flat; method=:akima).data[4, 1] ≈ 5.0 atol=1e-12

        # Moving mean/median widening when gap exceeds window width
        ts_wide = TimeSeriesData([1.0, 2.0, NaN, NaN, NaN, NaN, NaN, 10.0, 12.0])
        imp_wm = impute_data(ts_wide; method=:moving_mean, window=3)
        imp_wmd = impute_data(ts_wide; method=:moving_median, window=3)
        @test imp_wm.data[5, 1] ≈ 6.0 atol=1e-12
        @test imp_wmd.data[5, 1] ≈ 6.0 atol=1e-12

        # BSM: trigonometric seasonal, short-series fallback & constant seasonal series
        t_q = collect(1:24)
        y_q = 5.0 .+ 0.3 .* t_q .+ 2.0 .* sin.(2π .* t_q ./ 4.0)
        y_q_g = copy(y_q)
        y_q_g[11] = NaN
        imp_trig = impute_data(TimeSeriesData(y_q_g; frequency=Quarterly);
                               method=:kalman_bsm, s=4, seasonal=:trigonometric)
        @test abs(imp_trig.data[11, 1] - y_q[11]) < 0.25
        y_short_bsm = collect(1.0:10.0)
        y_short_bsm[5] = NaN
        imp_bsm_fb = impute_data(TimeSeriesData(y_short_bsm; frequency=Monthly); method=:kalman_bsm)
        @test imp_bsm_fb.data[5, 1] ≈ 5.0 atol=1e-5
        y_c_bsm = fill(7.0, 16)
        y_c_bsm[8] = NaN
        @test impute_data(TimeSeriesData(y_c_bsm; frequency=Quarterly); method=:kalman_bsm).data[8, 1] == 7.0

        # Kalman ARIMA: constant, p/d/q kwargs, (1,1,1), (1,0,1), (0,2,0) quadratic, catch fallback
        y_c_ar = [4.0, NaN, 4.0, 4.0, 4.0, 4.0]
        @test impute_data(TimeSeriesData(y_c_ar); method=:kalman_arima).data[2, 1] == 4.0

        rng = Xoshiro(112512)
        y_arma = zeros(36)
        e_arma = 0.4 .* randn(rng, 36)
        for t in 2:36
            y_arma[t] = 0.6 * y_arma[t - 1] + e_arma[t] + 0.3 * e_arma[t - 1]
        end
        y_arma_g = copy(y_arma)
        y_arma_g[18] = NaN
        imp_pdq = impute_data(TimeSeriesData(y_arma_g); method=:kalman_arima, p=1, d=0, q=0)
        imp_101 = impute_data(TimeSeriesData(y_arma_g); method=:kalman_arima, order=(1, 0, 1))
        @test abs(imp_pdq.data[18, 1] - y_arma[18]) < 1.2
        @test abs(imp_101.data[18, 1] - y_arma[18]) < 1.2

        y_i11 = cumsum(y_arma)
        y_i11_g = copy(y_i11)
        y_i11_g[18] = NaN
        imp_111 = impute_data(TimeSeriesData(y_i11_g); method=:kalman_arima, order=(1, 1, 1))
        @test abs(imp_111.data[18, 1] - y_i11[18]) < 1.5

        # Exact analytical minimizer of sum((Delta^2 y)^2) on squares with y[5]=NaN is 25.0 (linear gives 26.0)
        y_sq = Float64.(1:10) .^ 2
        y_sq[5] = NaN
        imp_d2 = impute_data(TimeSeriesData(y_sq); method=:kalman_arima, order=(0, 2, 0))
        @test abs(imp_d2.data[5, 1] - 25.0) < 0.05

        # Over-specified order=(5,0,5) on short series triggers AR(1) fallback cleanly
        y_fb = [1.0, 2.0, 1.5, NaN, 2.5, 3.0, 2.0, 2.5]
        imp_fb = impute_data(TimeSeriesData(y_fb); method=:kalman_arima, order=(5, 0, 5))
        @test 1.0 <= imp_fb.data[4, 1] <= 3.5

        # _imp_seasonal_period across all frequencies & :auto dispatch branches
        @test MacroEconometricModels._imp_seasonal_period(Daily) == 7
        @test MacroEconometricModels._imp_seasonal_period(Weekly) == 52
        @test MacroEconometricModels._imp_seasonal_period(SemiAnnual) == 2
        @test MacroEconometricModels._imp_seasonal_period(Monthly) == 12
        @test MacroEconometricModels._imp_seasonal_period(Quarterly) == 4
        @test MacroEconometricModels._imp_seasonal_period(Yearly) == 1

        @test impute_data(TimeSeriesData([1.0, NaN, 3.0, 4.0, 5.0]; frequency=Yearly);
                          method=:auto, return_result=true).method === :kalman_trend
        @test impute_data(TimeSeriesData([1.0 NaN; 2.0 NaN; 3.0 NaN; 4.0 NaN]);
                          method=:auto, return_result=true).method === :kalman_trend
        @test impute_data(TimeSeriesData([1.0 5.0; NaN 5.0; 3.0 5.0; 4.0 5.0]);
                          method=:auto, return_result=true).method === :em_pca
        X_a = hcat(collect(1.0:8.0), 2.0 .* collect(1.0:8.0))
        X_a[4, 1] = NaN
        @test impute_data(TimeSeriesData(X_a); method=:auto, return_result=true).method === :dfm
        @test impute_data(CrossSectionData([1.0 2.0; NaN 4.0; 3.0 6.0; 4.0 8.0]);
                          method=:auto, seed=1, return_result=true).method === :pmm
        pd_auto = PanelData{Float64}(
            reshape([1.0, NaN, 3.0, 2.0, 4.0, 6.0], 6, 1), ["y"], Yearly, [1],
            [1, 1, 1, 2, 2, 2], [1, 2, 3, 1, 2, 3], nothing,
            ["a", "b"], 2, 1, 6, true, "", Dict{String,String}(), Symbol[], nothing,
        )
        @test impute_data(pd_auto; method=:auto, return_result=true).method === :mc_nnm
    end

    # =========================================================================
    # 4. Family C corners: group_median, hot_deck, kNN, EM-MVN, PMM & MICE
    # =========================================================================
    @testset "Family C corners: groups, kNN, EM-MVN, PMM & MICE" begin
        # :group_mean & :group_median on skewed groups, empty-group fallback & all-NaN col
        mat_g = hcat([1.0, 1.0, 100.0, NaN, 10.0, 20.0, NaN, NaN], fill(NaN, 8))
        grp_g = [1, 1, 1, 1, 2, 2, 3, 3]
        cs_g = CrossSectionData(mat_g; varnames=["y", "empty"])
        @test_throws ArgumentError impute_data(cs_g; method=:group_median)
        @test_throws ArgumentError impute_data(cs_g; method=:group_mean, groups=[1, 2])
        @test_throws ArgumentError impute_data(cs_g; method=:group_median, groups=[1, 2])
        @test_throws ArgumentError impute_data(cs_g; method=:hot_deck, groups=[1, 2])

        imp_gm = impute_data(cs_g; method=:group_mean, groups=grp_g)
        imp_gmed = impute_data(cs_g; method=:group_median, groups=grp_g)
        obs_all = [1.0, 1.0, 100.0, 10.0, 20.0]
        @test imp_gm.data[4, 1] ≈ mean([1.0, 1.0, 100.0]) atol=1e-12
        @test imp_gmed.data[4, 1] ≈ 1.0 atol=1e-12
        @test imp_gm.data[7, 1] ≈ mean(obs_all) atol=1e-12
        @test imp_gmed.data[7, 1] ≈ median(obs_all) atol=1e-12
        @test all(isnan, imp_gm.data[:, 2]) && all(isnan, imp_gmed.data[:, 2])

        # :hot_deck with groups enforces donor-pool isolation & empty-group global fallback
        mat_hd = reshape([10.0, 20.0, NaN, 100.0, 200.0, NaN, NaN], 7, 1)
        grp_hd = [1, 1, 1, 2, 2, 2, 3]
        cs_hd = CrossSectionData(mat_hd; varnames=["v"])
        hd_a = impute_data(cs_hd; method=:hot_deck, groups=grp_hd, seed=55)
        hd_b = impute_data(cs_hd; method=:hot_deck, groups=grp_hd, seed=55)
        @test hd_a.data == hd_b.data
        @test hd_a.data[3, 1] in (10.0, 20.0)
        @test hd_a.data[6, 1] in (100.0, 200.0)
        @test hd_a.data[7, 1] in (10.0, 20.0, 100.0, 200.0)

        # :knn corners: no predictors (cont & binary), zero overlap, exact d==0.0 match
        cs_k1 = CrossSectionData(reshape([2.0, 4.0, NaN, 6.0], 4, 1))
        @test impute_data(cs_k1; method=:knn, k=2).data[3, 1] ≈ 4.0 atol=1e-12
        cs_k1b = CrossSectionData(reshape([1.0, 1.0, 0.0, NaN], 4, 1))
        @test impute_data(cs_k1b; method=:knn, k=2).data[4, 1] == 1.0

        mat_k = [2.0 7.0; 2.0 9.0; 10.0 1000.0; 2.0 NaN; NaN NaN]
        imp_k = impute_data(CrossSectionData(mat_k; varnames=["x", "y"]); method=:knn, k=3)
        @test imp_k.data[4, 2] ≈ 8.0 atol=1e-12
        @test imp_k.data[5, 2] ≈ mean([7.0, 9.0, 1000.0]) atol=1e-12

        # :em_mvn corners: all-const, active-complete+const-NaN, all-NaN row + non-monotone
        mat_ec = hcat([3.0, NaN, 3.0, 3.0], fill(NaN, 4))
        res_ec = impute_data(CrossSectionData(mat_ec); method=:em_mvn, return_result=true)
        @test all(==(3.0), res_ec.data.data[:, 1]) && all(isnan, res_ec.data.data[:, 2])
        @test res_ec.converged && res_ec.iterations == 0

        mat_ac = [1.0 2.0 7.0; 2.0 4.0 NaN; 3.0 5.0 7.0; 4.0 8.0 7.0]
        res_ac = impute_data(CrossSectionData(mat_ac); method=:em_mvn, return_result=true)
        @test res_ac.data.data[2, 3] == 7.0 && res_ac.iterations == 0

        rng = Xoshiro(112513)
        z1 = randn(rng, 40)
        z2 = 1.5 .* z1 .+ 0.3 .* randn(rng, 40)
        z3 = 0.8 .* z1 .- 0.5 .* z2 .+ 0.2 .* randn(rng, 40)
        mat_nm = hcat(z1, z2, z3, fill(7.0, 40))
        mat_nm[1, 1] = NaN
        mat_nm[2, 2] = NaN
        mat_nm[3, 3] = NaN
        mat_nm[4, 4] = NaN
        mat_nm[5, 1:3] .= NaN
        imp_nm = impute_data(CrossSectionData(mat_nm); method=:em_mvn)
        @test all(isfinite, imp_nm.data[5, 1:3]) && imp_nm.data[5, 4] == 7.0
        @test imp_nm.data[4, 4] == 7.0 && all(isfinite, imp_nm.data[1:3, 1:3])
        # Row-order permutation invariance of :em_mvn
        perm_r = randperm(rng, 40)
        imp_nm_p = impute_data(CrossSectionData(mat_nm[perm_r, :]); method=:em_mvn)
        @test imp_nm_p.data[findfirst(==(1), perm_r), 1] ≈ imp_nm.data[1, 1] atol=1e-7

        # :pmm & :mice: bayes_linear vs pmm, collinear predictors, const col, 1-col, n_o < 5
        x_p = randn(rng, 60)
        y_p = 2.5 .* x_p .+ 0.4 .* randn(rng, 60)
        y_p_m = copy(y_p)
        y_p_m[1:10] .= NaN
        cs_bl = CrossSectionData(hcat(x_p, 2.0 .* x_p, y_p_m); varnames=["x1", "x2_dup", "y"])
        obs_yp = Set(y_p[11:60])
        imp_pmm = impute_data(cs_bl; method=:pmm, k_donors=5, seed=21)
        imp_bl_a = impute_data(cs_bl; method=:mice, mice_continuous=:bayes_linear, max_cycles=4, seed=22)
        imp_bl_b = impute_data(cs_bl; method=:mice, mice_continuous=:bayes_linear, max_cycles=4, seed=22)
        @test imp_bl_a.data == imp_bl_b.data
        @test all(v -> v in obs_yp, imp_pmm.data[1:10, 3])
        @test any(v -> !(v in obs_yp), imp_bl_a.data[1:10, 3])
        @test cor(imp_bl_a.data[1:10, 3], y_p[1:10]) > 0.85

        # Complete target col via vars=[1], constant 1-obs target col & single-col PMM/MICE
        res_inc0 = impute_data(CrossSectionData([1.0 NaN; 2.0 4.0; 3.0 6.0]);
                               method=:pmm, vars=1, return_result=true)
        @test res_inc0.n_imputed == [0, 0] && res_inc0.iterations == 0
        cs_c1 = CrossSectionData(hcat([1.0, 2.0, 3.0, 4.0, 5.0], [9.0, NaN, NaN, NaN, NaN]))
        @test all(==(9.0), impute_data(cs_c1; method=:mice, max_cycles=2, seed=3).data[:, 2])
        cs_1c = CrossSectionData(reshape([1.0, 2.0, 3.0, NaN, NaN], 5, 1))
        @test all(v -> v in (1.0, 2.0, 3.0), impute_data(cs_1c; method=:pmm, seed=4).data[4:5, 1])

        # n_o < 5 binary & count fallback in :mice (and integer non-neg domain clamping)
        mat_sm = hcat(Float64.(1:10),
                      vcat([0.0, 1.0, 1.0], fill(NaN, 7)),
                      vcat([0.0, 2.0, 4.0], fill(NaN, 7)))
        imp_sm = impute_data(CrossSectionData(mat_sm; varnames=["x", "bin", "cnt"]);
                             method=:mice, max_cycles=2, seed=8)
        @test all(v -> v == 0.0 || v == 1.0, imp_sm.data[4:10, 2])
        @test all(v -> isinteger(v) && v >= 0.0, imp_sm.data[4:10, 3])
        @test MacroEconometricModels._imp_pmm_column!(
            [1.0 2.0; 2.0 NaN], [1], [2], [5.0], [1], 3, Xoshiro(7)) == [5.0]

        # Discrete integer non-negative clamping (preserve_domain=true vs false on spline overshoot)
        y_cnt2 = Float64[10, 10, 10, 10, 10, 0, NaN, 0, 0, 0, 0, 0, 0, 0, 0]
        imp_dom_on = impute_data(TimeSeriesData(y_cnt2); method=:cubic_spline, preserve_domain=true)
        imp_dom_off = impute_data(TimeSeriesData(y_cnt2); method=:cubic_spline, preserve_domain=false)
        @test imp_dom_off.data[7, 1] < 0.0
        @test imp_dom_on.data[7, 1] == 0.0 && isinteger(imp_dom_on.data[7, 1])
    end

    # =========================================================================
    # 5. Family D unbalanced/degenerate corners, max_gap & metadata propagation
    # =========================================================================
    @testset "Family D corners, Panel/TS max_gap & metadata" begin
        rng = Xoshiro(112514)
        # Unbalanced PanelData with non-consecutive time_id, cohort_id, time_labels & all-NaN entity
        gid_u = [1, 1, 1, 2, 3, 3, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 6, 6, 6, 6]
        tid_u = [1, 2, 4, 4, 2, 7, 1, 2, 4, 7, 10, 1, 2, 4, 7, 10, 1, 2, 4, 7]
        cohort_u = [g <= 3 ? 4 : 0 for g in gid_u]
        tlbl_u = ["t$t" for t in tid_u]
        y_u = [NaN, NaN, NaN, 5.0, 2.0, NaN,
               10.0, NaN, 12.0, 15.0, NaN,
               20.0, NaN, NaN, 26.0, 29.0,
               30.0, 31.0, 33.0, 36.0]
        pd_u = PanelData{Float64}(
            reshape(y_u, :, 1), ["y"], Yearly, [1], gid_u, tid_u, cohort_u,
            ["e$g" for g in 1:6], 6, 1, length(gid_u), false,
            "panel desc", Dict("y" => "outcome"), [:test_ref], tlbl_u,
        )
        for meth in (:panel_em_pca, :mc_nnm, :group_mean, :group_median, :hot_deck)
            imp_u = impute_data(pd_u; method=meth, seed=19)
            @test imp_u.cohort_id == cohort_u
            @test imp_u.time_labels == tlbl_u
            @test imp_u.desc == "panel desc"
            @test imp_u.vardesc == Dict("y" => "outcome")
            @test imp_u.source_refs == [:test_ref]
            @test imp_u.data[isfinite.(y_u), 1] == y_u[isfinite.(y_u)]
        end

        # max_gap=1 on PanelData for Family C & Family D (gap len 1 filled, gap len 2 kept NaN)
        for meth in (:mean, :mc_nnm, :panel_em_pca)
            imp_mg = impute_data(pd_u; method=meth, max_gap=1)
            @test isfinite(imp_mg.data[8, 1])      # entity 4 gap len 1
            @test all(isnan, imp_mg.data[13:14, 1]) # entity 5 gap len 2
        end
        # max_gap=1 on TimeSeriesData for Family C (:mean)
        ts_c_mg = TimeSeriesData([1.0, NaN, 3.0, NaN, NaN, 6.0])
        imp_tc_mg = impute_data(ts_c_mg; method=:mean, max_gap=1)
        @test isfinite(imp_tc_mg.data[2, 1]) && all(isnan, imp_tc_mg.data[4:5, 1])

        # Pure additive two-way FE: early exit (iterations == 1, exact recovery)
        G_fe, T_fe = 5, 6
        α_fe = [1.0, 4.0, -2.0, 3.0, 0.5]
        γ_fe = [0.0, 2.0, -1.0, 1.5, 3.0, -0.5]
        Y_fe = α_fe .+ γ_fe'
        obs_fe = trues(G_fe, T_fe)
        obs_fe[2, 3] = false
        obs_fe[4, 5] = false
        Y_fe_m = copy(Y_fe)
        Y_fe_m[.!obs_fe] .= NaN
        out_p_fe, cv_p_fe, it_p_fe = MacroEconometricModels._imp_panel_em_pca_matrix(Y_fe_m, obs_fe, nothing)
        out_m_fe, cv_m_fe, it_m_fe = MacroEconometricModels._imp_mc_nnm_matrix(Y_fe_m, obs_fe, nothing)
        @test cv_p_fe && it_p_fe == 1 && isapprox(out_p_fe, Y_fe; atol=1e-10)
        @test cv_m_fe && it_m_fe == 1 && isapprox(out_m_fe, Y_fe; atol=1e-10)

        # Degenerate n_obs == 0 & complete matrix + max_rank == 1 + noisy MC-NNM (skips debiased polish)
        out_0p, _, it_0p = MacroEconometricModels._imp_panel_em_pca_matrix(fill(NaN, 2, 3), falses(2, 3), nothing)
        out_0m, _, it_0m = MacroEconometricModels._imp_mc_nnm_matrix(fill(NaN, 2, 3), falses(2, 3), nothing)
        @test all(isnan, out_0p) && it_0p == 0 && all(isnan, out_0m) && it_0m == 0
        out_fp, _, it_fp = MacroEconometricModels._imp_panel_em_pca_matrix(Y_fe, trues(G_fe, T_fe), nothing)
        out_fm, _, it_fm = MacroEconometricModels._imp_mc_nnm_matrix(Y_fe, trues(G_fe, T_fe), nothing)
        @test out_fp == Y_fe && it_fp == 0 && out_fm == Y_fe && it_fm == 0

        # max_rank == 1 (G = 2): two-way FE + rank-1 L leaves single-obs column t=4 unidentified,
        # so exact fixed point is Y[2, 4] - mean_{t!=4}(Y[2, t] - Y[1, t]) = 8 - 32/7 = 24/7.
        Y_mr1 = [1.0, 2.0] * [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]'
        obs_mr1 = trues(2, 8)
        obs_mr1[1, 4] = false
        Y_mr1_m = copy(Y_mr1)
        Y_mr1_m[1, 4] = NaN
        out_mr1, cv_mr1, _ = MacroEconometricModels._imp_panel_em_pca_matrix(Y_mr1_m, obs_mr1, nothing)
        @test cv_mr1 && isapprox(out_mr1[1, 4], 24.0 / 7.0; atol=1e-8)

        Y_ns = (randn(rng, 10, 1) * randn(rng, 1, 12)) .+ 0.25 .* randn(rng, 10, 12)
        obs_ns = rand(rng, 10, 12) .> 0.15
        Y_ns_m = copy(Y_ns)
        Y_ns_m[.!obs_ns] .= NaN
        out_ns, _, _ = MacroEconometricModels._imp_mc_nnm_matrix(Y_ns_m, obs_ns, nothing; max_iter=120, tol=1e-6)
        miss_ns = .!obs_ns
        mean_ns = mean(Y_ns[obs_ns])
        @test sqrt(mean((out_ns[miss_ns] .- Y_ns[miss_ns]) .^ 2)) < sqrt(mean((mean_ns .- Y_ns[miss_ns]) .^ 2))
    end

    # =========================================================================
    # 6. Validation, scalar vars, internal guards & >20-variable show/report
    # =========================================================================
    @testset "Validation, scalar vars, guards & wide display" begin
        ts_v = TimeSeriesData([1.0 2.0; NaN 4.0; 3.0 6.0; 4.0 8.0]; varnames=["a", "b"])
        cs_v = CrossSectionData([1.0 2.0; NaN 4.0; 3.0 6.0; 4.0 8.0]; varnames=["a", "b"])
        pd_v = PanelData{Float64}(
            [1.0; NaN; 3.0; 2.0; 4.0; 6.0;;], ["a"], Yearly, [1],
            [1, 1, 1, 2, 2, 2], [1, 2, 3, 1, 2, 3], nothing,
            ["x", "y"], 2, 1, 6, true, "", Dict{String,String}(), Symbol[], nothing,
        )
        @test_throws ArgumentError impute_data(cs_v; method=:mice, max_cycles=0)
        @test_throws ArgumentError impute_data(ts_v; method=:em_pca, r=0)
        @test_throws ArgumentError impute_data(pd_v; method=:mc_nnm, lambda=NaN)
        @test_throws ArgumentError impute_data(pd_v; method=:mc_nnm, lambda=Inf)
        @test_throws ArgumentError impute_data(ts_v; method=:group_mean)
        @test_throws ArgumentError impute_data(ts_v; method=:group_median)
        @test_throws ArgumentError impute_data(pd_v; method=:bogus)
        @test_throws ArgumentError impute_data(pd_v; method=:fhlz)
        @test_throws ArgumentError impute_data(pd_v; method=:em_pca)

        # Scalar vars (Integer, Symbol, String) & rng=nothing
        r_vi = impute_data(ts_v; method=:linear, vars=1, return_result=true)
        r_vs = impute_data(ts_v; method=:linear, vars=:a, return_result=true)
        r_vt = impute_data(ts_v; method=:linear, vars="a", return_result=true)
        @test r_vi.data.data[2, 1] ≈ 2.0 atol=1e-12
        @test r_vs.data.data == r_vi.data.data && r_vt.data.data == r_vi.data.data
        r_rn = impute_data(cs_v; method=:hot_deck, rng=nothing, seed=321)
        @test r_rn.data[2, 1] in (1.0, 3.0, 4.0)

        # Defensive internal helpers
        @test MacroEconometricModels._imp_column_times([1, 3, 2, 4]) == [1.0, 2.0, 3.0, 4.0]
        v0 = Float64[]
        MacroEconometricModels._imp_apply_edge_and_gap_mask!(v0, Bool[], false, 2)
        @test isempty(v0)
        L_ind = MacroEconometricModels._imp_psd_factor([-0.1 0.0; 0.0 4.0])
        @test L_ind * L_ind' ≈ [0.0 0.0; 0.0 4.0] atol=1e-12
        @test size(MacroEconometricModels._imp_safe_inv_psd(zeros(0, 0))) == (0, 0)
        P_exp = MacroEconometricModels._imp_stationary_P0(reshape([1.2], 1, 1), reshape([2.0], 1, 1))
        @test P_exp ≈ reshape([2e4], 1, 1) atol=1e-6
        @test MacroEconometricModels._imp_column_kind(Float64[]) === :empty
        @test MacroEconometricModels._imp_column_kind([3.0, 3.0]) === :constant
        @test MacroEconometricModels._imp_column_kind([0.0, 1.0, 1.0]) === :binary
        @test MacroEconometricModels._imp_column_kind([0.0, 1.0, 3.0]) === :count
        @test MacroEconometricModels._imp_column_kind([0.5, 1.5, 2.5]) === :continuous
        @test_throws ArgumentError MacroEconometricModels._imp_family_a_vector(
            [1.0, NaN, 3.0], [1.0, 2.0, 3.0], :bogus, Yearly, true, nothing, 3, (;))

        # >20 affected variables show note, MIME"text/plain" show & stdout report
        mat_w = repeat(collect(1.0:4.0), 1, 22)
        for j in 1:22
            mat_w[2, j] = NaN
        end
        res_w = impute_data(TimeSeriesData(mat_w; varnames=["v$j" for j in 1:22]);
                            method=:linear, return_result=true)
        buf = IOBuffer()
        show(buf, MIME"text/plain"(), res_w)
        txt = String(take!(buf))
        @test occursin("2 additional affected variables omitted.", txt)
        redirect_stdout(devnull) do
            report(res_w)
        end
    end
end
