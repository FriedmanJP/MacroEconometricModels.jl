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

@testset "Single Imputation Suite v2.2 (#1125)" begin

    # =========================================================================
    # Pillar 1: Family A — Exact Polynomial, Monotonicity & Kalman Recovery
    # =========================================================================
    @testset "Family A: curve & local imputers" begin
        # Exact degree-1 recovery under irregular calendar spacing
        ti = [1, 2, 4, 7, 10, 12]
        y_lin = 3.0 .+ 2.5 .* Float64.(ti)
        y_gap = copy(y_lin)
        y_gap[[2, 4]] .= NaN
        ts_lin = TimeSeriesData(y_gap; varname="y", time_index=ti)

        for meth in (:linear, :pchip, :cubic_spline, :akima)
            imp = impute_data(ts_lin; method=meth)
            @test all(isfinite, imp.data)
            @test imp.data[[2, 4], 1] ≈ y_lin[[2, 4]] atol=1e-11
            # Observed cells preserved bit-exactly
            @test imp.data[[1, 3, 5, 6], 1] == y_gap[[1, 3, 5, 6]]
        end

        # Natural cubic spline dramatically outperforms linear on smooth sine with y''(0)=y''(L)=0
        x_s = collect(0.0:0.5:10.0)
        y_s = sin.(π .* x_s ./ 10.0)
        y_s_gap = copy(y_s)
        y_s_gap[[5, 9, 14]] .= NaN
        ts_s = TimeSeriesData(y_s_gap; varname="s")
        err_sp = maximum(abs.(impute_data(ts_s; method=:cubic_spline).data[[5, 9, 14], 1] .- y_s[[5, 9, 14]]))
        err_ln = maximum(abs.(impute_data(ts_s; method=:linear).data[[5, 9, 14], 1] .- y_s[[5, 9, 14]]))
        @test err_sp < 1e-3
        @test err_sp < err_ln / 10.0

        # Monotonicity preservation: PCHIP avoids cubic-spline Gibbs overshoot on step jump
        y_step = [0.0, 0.0, 0.0, 0.0, NaN, NaN, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0]
        ts_step = TimeSeriesData(y_step; varname="step")
        imp_pchip = impute_data(ts_step; method=:pchip)
        @test all(diff(imp_pchip.data[:, 1]) .>= -1e-14)
        @test all(0.0 .<= imp_pchip.data[[5, 6], 1] .<= 10.0)
        # Smooth jump with steep transition where natural cubic spline overshoots [0, 10]
        y_os = [0.0, 0.0, 0.0, 0.0, 0.0, 10.0, NaN, 10.0, 10.0, 10.0, 10.0, 10.0]
        imp_p_os = impute_data(TimeSeriesData(y_os); method=:pchip)
        imp_c_os = impute_data(TimeSeriesData(y_os); method=:cubic_spline)
        @test 0.0 <= imp_p_os.data[7, 1] <= 10.0
        @test imp_c_os.data[7, 1] > 10.0 + 0.1

        # LOCF / NOCB and edge handling (fill_edges=false vs true)
        y_edge = [NaN, NaN, 10.0, NaN, 20.0, NaN, 30.0, NaN, NaN]
        ts_edge = TimeSeriesData(y_edge; varname="e")
        locf_ne = impute_data(ts_edge; method=:locf, fill_edges=false)
        @test all(isnan, locf_ne.data[[1, 2, 8, 9], 1])
        @test locf_ne.data[[4, 6], 1] == [10.0, 20.0]

        locf_fe = impute_data(ts_edge; method=:locf, fill_edges=true)
        @test all(isnan, locf_fe.data[[1, 2], 1])  # LOCF cannot backfill leading edge
        @test locf_fe.data[[4, 6, 8, 9], 1] == [10.0, 20.0, 30.0, 30.0]

        nocb_fe = impute_data(ts_edge; method=:nocb, fill_edges=true)
        @test nocb_fe.data[[1, 2, 4, 6], 1] == [10.0, 10.0, 20.0, 30.0]
        @test all(isnan, nocb_fe.data[[8, 9], 1])  # NOCB cannot forward-fill trailing edge

        lin_fe = impute_data(ts_edge; method=:linear, fill_edges=true)
        @test all(isfinite, lin_fe.data)
        @test lin_fe.data[[1, 2, 4, 6, 8, 9], 1] ≈ [10.0, 10.0, 15.0, 25.0, 30.0, 30.0] atol=1e-12

        # Moving mean & moving median with outlier resistance
        y_mv = [1.0, 2.0, NaN, 3.0, 100.0, 4.0, 5.0]
        ts_mv = TimeSeriesData(y_mv; varname="mv")
        imp_mmean = impute_data(ts_mv; method=:moving_mean, k=5)
        imp_mmed = impute_data(ts_mv; method=:moving_median, k=5)
        @test imp_mmean.data[3, 1] ≈ mean([1.0, 2.0, 3.0, 100.0]) atol=1e-12
        @test imp_mmed.data[3, 1] ≈ median([1.0, 2.0, 3.0, 100.0]) atol=1e-12
        @test imp_mmed.data[3, 1] < imp_mmean.data[3, 1]
    end

    @testset "Family A: state-space Kalman smoothers" begin
        # Local linear trend exact recovery on [1..10] with y[5] = NaN (#1125)
        y_tr = collect(1.0:10.0)
        y_tr[5] = NaN
        ts_tr = TimeSeriesData(y_tr; varname="trend")
        res_tr = impute_data(ts_tr; method=:kalman_trend, return_result=true)
        @test res_tr.data.data[5, 1] ≈ 5.0 atol=1e-5
        @test res_tr.n_imputed == [1]
        @test res_tr.method === :kalman_trend

        # Local level recovers flat noisy/interior level cleanly
        y_lv = [5.0, 5.0, 5.0, NaN, 5.0, 5.0, 5.0, 5.0]
        imp_lv = impute_data(TimeSeriesData(y_lv); method=:kalman_level)
        @test imp_lv.data[4, 1] ≈ 5.0 atol=1e-10
        y_lv2 = [10.0, 10.2, 9.8, NaN, 10.1, 9.9, 10.0, 10.2, 9.8, 10.0]
        imp_lv2 = impute_data(TimeSeriesData(y_lv2); method=:kalman_level)
        @test abs(imp_lv2.data[4, 1] - 10.0) < 0.25

        # BSM recovers seasonal quarterly series accurately
        t_idx = collect(1:32)
        seas = [2.0, -1.0, -3.0, 2.0]
        y_bsm_true = 10.0 .+ 0.5 .* t_idx .+ [seas[mod1(t, 4)] for t in t_idx]
        y_bsm_gap = copy(y_bsm_true)
        y_bsm_gap[15] = NaN
        dts_q = [Date(2015, 1, 1) + Month(3 * (i - 1)) for i in 1:32]
        ts_bsm = TimeSeriesData(y_bsm_gap; varname="q_seas", frequency=Quarterly, dates=dts_q)
        imp_bsm = impute_data(ts_bsm; method=:kalman_bsm)
        imp_lin_s = impute_data(ts_bsm; method=:linear)
        @test abs(imp_bsm.data[15, 1] - y_bsm_true[15]) < 0.2
        @test abs(imp_bsm.data[15, 1] - y_bsm_true[15]) < abs(imp_lin_s.data[15, 1] - y_bsm_true[15])

        # :auto picks :kalman_bsm on seasonal univariate TimeSeriesData
        res_auto_q = impute_data(ts_bsm; method=:auto, return_result=true)
        @test res_auto_q.method === :kalman_bsm

        # ARIMA(0,1,0) exact random-walk bridge & AR(1) interior recovery
        y_rw = [10.0, 20.0, NaN, 40.0, 50.0, 60.0, 70.0, 80.0]
        imp_rw = impute_data(TimeSeriesData(y_rw); method=:kalman_arima, order=(0, 1, 0))
        @test imp_rw.data[3, 1] ≈ 30.0 atol=1e-6

        rng = Xoshiro(112501)
        n_ar = 80
        y_ar = zeros(n_ar)
        for t in 2:n_ar
            y_ar[t] = 0.8 * y_ar[t - 1] + 0.5 * randn(rng)
        end
        y_ar_gap = copy(y_ar)
        y_ar_gap[40] = NaN
        imp_ar = impute_data(TimeSeriesData(y_ar_gap); method=:kalman_arima, order=(1, 0, 0))
        @test isfinite(imp_ar.data[40, 1])
        @test abs(imp_ar.data[40, 1] - 0.8 * (y_ar[39] + y_ar[41]) / (1.0 + 0.8^2)) < 0.35

        # Default :kalman_arima (order=nothing via auto_arima) on stationary (d=0) & integrated (d=1)
        imp_ar_auto = impute_data(TimeSeriesData(y_ar_gap); method=:kalman_arima)
        @test isfinite(imp_ar_auto.data[40, 1])
        @test abs(imp_ar_auto.data[40, 1] - 0.8 * (y_ar[39] + y_ar[41]) / (1.0 + 0.8^2)) < 0.45
        y_int = cumsum(randn(rng, 80))
        y_int_gap = copy(y_int)
        y_int_gap[40] = NaN
        imp_int_auto = impute_data(TimeSeriesData(y_int_gap); method=:kalman_arima)
        @test isfinite(imp_int_auto.data[40, 1])
        @test abs(imp_int_auto.data[40, 1] - 0.5 * (y_int[39] + y_int[41])) < 1.5
    end

    # =========================================================================
    # Pillar 2: Family B — Multivariate Macro TS (DFM, EM-PCA, GDFM, FHLZ)
    # =========================================================================
    @testset "Family B: multivariate macro time series" begin
        rng = Xoshiro(112502)
        T_f, N_f, r_f = 60, 8, 2
        F_true = randn(rng, T_f, r_f)
        Lambda = randn(rng, N_f, r_f)
        X_lr = F_true * Lambda'
        X_lr_gap = copy(X_lr)
        X_lr_gap[15, 2] = NaN
        X_lr_gap[30, 5] = NaN
        X_lr_gap[42, 7] = NaN
        ts_lr = TimeSeriesData(X_lr_gap; varnames=["v$j" for j in 1:N_f])

        # EM-PCA exact noiseless low-rank recovery (explicit r and Bai-Ng auto-r)
        res_pca = impute_data(ts_lr; method=:em_pca, r=2, return_result=true)
        @test maximum(abs.(res_pca.data.data[res_pca.imputed_mask] .- X_lr[res_pca.imputed_mask])) < 1e-8
        @test res_pca.converged
        res_pca_auto = impute_data(ts_lr; method=:em_pca, return_result=true)
        @test maximum(abs.(res_pca_auto.data.data[res_pca_auto.imputed_mask] .- X_lr[res_pca_auto.imputed_mask])) < 1e-7

        # DFM with tcode_transform=true preserves trending I(1) level without zero-mean pull
        f_rw = cumsum(0.5 .+ 0.2 .* randn(rng, 48))
        Y_i1 = Matrix{Float64}(undef, 48, 4)
        for j in 1:4
            Y_i1[:, j] = exp.(4.0 .+ (0.8 + 0.1 * j) .* f_rw ./ 20.0 .+ 0.01 .* randn(rng, 48))
        end
        Y_i1_gap = copy(Y_i1)
        Y_i1_gap[25, 1] = NaN
        Y_i1_gap[48, 2] = NaN
        ts_i1 = TimeSeriesData(Y_i1_gap; varnames=["g$j" for j in 1:4], tcode=fill(5, 4))
        res_dfm = impute_data(ts_i1; method=:dfm, r=1, tcode_transform=true,
                              fill_edges=true, return_result=true)
        @test all(isfinite, res_dfm.data.data)
        @test all(res_dfm.data.data .> 0.0)
        rel_err_i1 = abs(res_dfm.data.data[25, 1] - Y_i1[25, 1]) / Y_i1[25, 1]
        @test rel_err_i1 < 0.03
        # Trailing ragged edge reconstructed accurately in levels
        @test abs(res_dfm.data.data[48, 2] - Y_i1[48, 2]) / Y_i1[48, 2] < 0.05

        # DFM with fill_edges=false keeps trailing ragged edge NaN while filling interior
        res_dfm_ne = impute_data(ts_i1; method=:dfm, r=1, fill_edges=false, return_result=true)
        @test isfinite(res_dfm_ne.data.data[25, 1])
        @test isnan(res_dfm_ne.data.data[48, 2])
        @test res_dfm_ne.n_remaining_nan[2] == 1

        # Univariate TimeSeriesData passed to :dfm auto-routes to :kalman_trend
        y_uni = collect(1.0:12.0)
        y_uni[6] = NaN
        imp_dfm_uni = impute_data(TimeSeriesData(y_uni); method=:dfm, fill_edges=true)
        @test imp_dfm_uni.data[6, 1] ≈ 6.0 atol=1e-5

        # GDFM and FHLZ spectral EM imputers on dynamic factor panel
        T_d, N_d = 45, 6
        eps_d = randn(rng, T_d + 2)
        X_dyn = Matrix{Float64}(undef, T_d, N_d)
        for j in 1:N_d, t in 1:T_d
            X_dyn[t, j] = (0.7 + 0.1 * j) * eps_d[t + 2] + 0.4 * eps_d[t + 1] + 0.05 * randn(rng)
        end
        X_dyn_gap = copy(X_dyn)
        X_dyn_gap[20, 2] = NaN
        X_dyn_gap[32, 4] = NaN
        ts_dyn = TimeSeriesData(X_dyn_gap; varnames=["d$j" for j in 1:N_d])
        res_gdfm = impute_data(ts_dyn; method=:gdfm, r=1, return_result=true)
        res_fhlz = impute_data(ts_dyn; method=:fhlz, r=1, n_perm=5, seed=77, return_result=true)
        @test all(isfinite, res_gdfm.data.data)
        @test all(isfinite, res_fhlz.data.data)
        @test mean(abs.(res_gdfm.data.data[res_gdfm.imputed_mask] .- X_dyn[res_gdfm.imputed_mask])) < 0.5
        @test mean(abs.(res_fhlz.data.data[res_fhlz.imputed_mask] .- X_dyn[res_fhlz.imputed_mask])) < 0.5
    end

    # =========================================================================
    # Pillar 3: Family D — Two-Way FE Panel EM-PCA & MC-NNM (Athey et al. 2021)
    # =========================================================================
    @testset "Family D: panel_em_pca & mc_nnm" begin
        rng = Xoshiro(112503)
        G, T_u, r_p = 15, 40, 2
        α_true = randn(rng, G) .* 2.0
        γ_true = randn(rng, T_u) .* 1.5
        L_true = randn(rng, G, r_p) * randn(rng, r_p, T_u)
        Y_full = α_true .+ γ_true' .+ L_true

        # Build panel with 15% random missingness across entities & time
        Y_miss = copy(Y_full)
        miss_pos = Tuple{Int,Int}[]
        for g in 1:G, t in 1:T_u
            if rand(rng) < 0.15
                Y_miss[g, t] = NaN
                push!(miss_pos, (g, t))
            end
        end
        rows = G * T_u
        mat_p = reshape(Y_miss', rows, 1)
        gid = repeat(1:G, inner=T_u)
        tid = repeat(1:T_u, outer=G)
        pd = PanelData{Float64}(
            mat_p, ["y"], Yearly, [1], gid, tid, nothing,
            ["e$g" for g in 1:G], G, 1, rows, true, "", Dict{String,String}(),
            Symbol[], nothing,
        )

        # Exact noiseless recovery via :panel_em_pca (explicit r=2 and auto-r)
        res_ppca = impute_data(pd; method=:panel_em_pca, r=2, return_result=true)
        res_ppca_auto = impute_data(pd; method=:panel_em_pca, return_result=true)
        full_vec = vec(Y_full')
        miss_lin = [isnan(mat_p[i, 1]) for i in 1:rows]
        @test maximum(abs.(res_ppca.data.data[miss_lin, 1] .- full_vec[miss_lin])) < 1e-9
        @test maximum(abs.(res_ppca_auto.data.data[miss_lin, 1] .- full_vec[miss_lin])) < 1e-9

        # Exact noiseless recovery via :mc_nnm with CV-selected λ
        res_mc = impute_data(pd; method=:mc_nnm, return_result=true)
        @test maximum(abs.(res_mc.data.data[miss_lin, 1] .- full_vec[miss_lin])) < 1e-9
        @test res_mc.n_remaining_nan == [0]

        # Explicit positive λ induces nuclear-norm shrinkage; huge λ collapses L -> 0 (pure 2-way FE)
        res_mc_big = impute_data(pd; method=:mc_nnm, lambda=1e3, return_result=true)
        res_mc_sm = impute_data(pd; method=:mc_nnm, lambda=1e-4, return_result=true)
        err_big = mean(abs.(res_mc_big.data.data[miss_lin, 1] .- full_vec[miss_lin]))
        err_sm = mean(abs.(res_mc_sm.data.data[miss_lin, 1] .- full_vec[miss_lin]))
        @test err_sm < 1e-2
        @test err_big > 0.5
        # Verify huge λ solution collapses L -> 0 (exact additive α_i + γ_t cross-difference = 0)
        Y_big = permutedims(reshape(res_mc_big.data.data[:, 1], T_u, G))
        miss_pairs = [(i, t) for (i, t) in miss_pos]
        @test all(isfinite, [Y_big[i, t] for (i, t) in miss_pairs])
        # Find two missing cells sharing rows/cols or verify L == 0 directly against two-way FE oracle
        α_chk = zeros(G)
        γ_chk = zeros(T_u)
        obs_b = isfinite.(Y_miss)
        for _ in 1:200
            for i in 1:G
                cols = findall(@view obs_b[i, :])
                α_chk[i] = mean(Y_miss[i, cols] .- γ_chk[cols])
            end
            for t in 1:T_u
                rows_t = findall(@view obs_b[:, t])
                γ_chk[t] = mean(Y_miss[rows_t, t] .- α_chk[rows_t])
            end
        end
        @test maximum(abs(Y_big[i, t] - (α_chk[i] + γ_chk[t])) for (i, t) in miss_pairs) < 1e-9

        # Issue #1125 exact cross-entity global factor test (where within-entity DFM fails by 1.4364)
        F_g = hcat(sin.(range(0, 4π; length=40)), cos.(range(0, 3π; length=40)))
        Lam_g = randn(rng, 15, 2)
        Y_g1 = Lam_g[:, 1] * F_g[:, 1]'
        Y_g2 = Lam_g[:, 2] * F_g[:, 2]'
        yg1_m, yg2_m = copy(Y_g1), copy(Y_g2)
        yg1_m[1, 10:15] .= NaN
        yg2_m[5, 20:25] .= NaN
        pd_glob = PanelData{Float64}(
            hcat(vec(yg1_m'), vec(yg2_m')), ["y1", "y2"], Yearly, [1, 1],
            repeat(1:15, inner=40), repeat(1:40, outer=15), nothing,
            ["c$g" for g in 1:15], 15, 2, 600, true, "", Dict{String,String}(),
            Symbol[], nothing,
        )
        res_glob = impute_data(pd_glob; method=:panel_em_pca, r=1, return_result=true)
        @test maximum(abs.(res_glob.data.data[10:15, 1] .- Y_g1[1, 10:15])) < 1e-10
        @test maximum(abs.(res_glob.data.data[160 .+ (20:25), 2] .- Y_g2[5, 20:25])) < 1e-10
    end

    # =========================================================================
    # Pillar 4: Family C — Cross-Sectional, Oracle EM-MVN, PMM & MICE
    # =========================================================================
    @testset "Family C: mean/median/group/hot_deck/knn/em_mvn/pmm/mice" begin
        rng = Xoshiro(112504)
        N_cs = 240
        x1 = randn(rng, N_cs)
        x2 = 2.0 .* x1 .+ 0.3 .* randn(rng, N_cs)
        bin_col = Float64.(x1 .+ 0.4 .* randn(rng, N_cs) .> 0.0)
        cnt_col = Float64.(rand(rng, 0:4, N_cs))
        grp = repeat([1, 2], inner=div(N_cs, 2))
        mat = hcat(x1, x2, bin_col, cnt_col)
        obs_orig = copy(mat)
        mat[1:15, 2] .= NaN
        mat[16:30, 3] .= NaN
        mat[31:45, 4] .= NaN
        cs = CrossSectionData(mat; varnames=["x1", "x2", "b", "cnt"],
                              obs_labels=["id_$i" for i in 1:N_cs],
                              weights=fill(1.5, N_cs))

        # :mean and :median preserve obs_labels & weights
        imp_mean = impute_data(cs; method=:mean)
        imp_med = impute_data(cs; method=:median)
        @test imp_mean.obs_labels == cs.obs_labels
        @test imp_mean.weights == cs.weights
        @test all(==(mean(obs_orig[16:end, 2])), imp_mean.data[1:15, 2])
        @test all(==(median(obs_orig[16:end, 2])), imp_med.data[1:15, 2])

        # :group_mean and :group_median require groups on CrossSectionData
        @test_throws ArgumentError impute_data(cs; method=:group_mean)
        imp_gm = impute_data(cs; method=:group_mean, groups=grp)
        g1_mean = mean(obs_orig[16:120, 2])
        @test all(≈(g1_mean), imp_gm.data[1:15, 2])

        # :hot_deck draws strictly from observed empirical support
        imp_hd = impute_data(cs; method=:hot_deck, seed=101)
        @test all(v -> v in obs_orig[16:end, 2], imp_hd.data[1:15, 2])

        # :knn inverse-distance accuracy & binary majority vote
        res_knn = impute_data(cs; method=:knn, k=5, return_result=true)
        @test cor(res_knn.data.data[1:15, 2], obs_orig[1:15, 2]) > 0.90
        @test all(v -> v == 0.0 || v == 1.0, res_knn.data.data[16:30, 3])

        # :em_mvn matches exact conditional expectation oracle μ_m + Σ_{mo} Σ_{oo}^{-1} (x_o - μ_o)
        X_mvn = hcat(x1, 3.0 .+ 1.8 .* x1 .+ 0.25 .* randn(rng, N_cs))
        X_mvn_gap = copy(X_mvn)
        X_mvn_gap[1:20, 2] .= NaN
        cs_mvn = CrossSectionData(X_mvn_gap; varnames=["z1", "z2"])
        res_em = impute_data(cs_mvn; method=:em_mvn, return_result=true)
        # Complete-case oracle for monotone pattern on col 2
        obs_c = X_mvn[21:end, :]
        β_cc = [ones(size(obs_c, 1)) obs_c[:, 1]] \ obs_c[:, 2]
        y_oracle = [ones(20) X_mvn[1:20, 1]] * β_cc
        @test maximum(abs.(res_em.data.data[1:20, 2] .- y_oracle)) < 1e-3
        @test res_em.converged

        # :pmm guarantees exact empirical support preservation
        res_pmm = impute_data(cs; method=:pmm, k_donors=5, seed=202, return_result=true)
        @test all(v -> v in obs_orig[16:end, 2], res_pmm.data.data[1:15, 2])
        @test all(v -> v == 0.0 || v == 1.0, res_pmm.data.data[16:30, 3])
        @test all(v -> v in obs_orig[vcat(1:30, 46:N_cs), 4], res_pmm.data.data[31:45, 4])

        # :mice handles continuous, binary {0,1}, and non-negative integer counts jointly
        res_mice = impute_data(cs; method=:mice, max_cycles=6, k_donors=5, seed=303, return_result=true)
        @test all(isfinite, res_mice.data.data)
        @test all(v -> v == 0.0 || v == 1.0, res_mice.data.data[16:30, 3])
        @test all(v -> isinteger(v) && v >= 0.0, res_mice.data.data[31:45, 4])
        @test cor(res_mice.data.data[1:15, 2], obs_orig[1:15, 2]) > 0.85

        # Variance preservation under MAR: :pmm preserves marginal spread far better than :mean
        x_mar = randn(rng, 400)
        y_mar = 2.5 .* x_mar .+ randn(rng, 400)
        y_mar_m = copy(y_mar)
        for i in 1:400
            prob_miss = 1.0 / (1.0 + exp(-(1.2 * x_mar[i] - 0.5)))
            rand(rng) < prob_miss && (y_mar_m[i] = NaN)
        end
        cs_mar = CrossSectionData(hcat(x_mar, y_mar_m); varnames=["x", "y"])
        var_true = var(y_mar)
        var_mean = var(impute_data(cs_mar; method=:mean).data[:, 2])
        var_pmm = var(impute_data(cs_mar; method=:pmm, seed=404).data[:, 2])
        @test abs(var_pmm - var_true) < abs(var_mean - var_true)
    end

    # =========================================================================
    # Pillar 5: Real Bundled Datasets (:fred_md, :ddcg, :mroz) & Edge Guards
    # =========================================================================
    @testset "Real bundled datasets & edge/gap guards" begin
        # Deterministic max_gap guard (gap len 1 & 2 filled, gap len 3 & 4 left NaN)
        y_g = [1.0, NaN, 3.0, NaN, NaN, 6.0, NaN, NaN, NaN, 10.0, NaN, NaN, NaN, NaN, 15.0]
        ts_g = TimeSeriesData(y_g; varname="g")
        res_g = impute_data(ts_g; method=:linear, max_gap=2, fill_edges=false, return_result=true)
        @test res_g.data.data[[2, 4, 5], 1] ≈ [2.0, 4.0, 5.0] atol=1e-12
        @test all(isnan, res_g.data.data[7:9, 1])
        @test all(isnan, res_g.data.data[11:14, 1])
        @test res_g.n_imputed == [3]
        @test res_g.n_remaining_nan == [7]

        # :fred_md — fill_edges=false leaves leading pre-inception NaNs intact
        fred = load_example(:fred_md)
        lead_col = findfirst(j -> isnan(fred.data[1, j]), 1:fred.n_vars)
        @test lead_col !== nothing
        n_orig_nan = count(isnan, fred.data)
        res_fred = impute_data(fred; method=:linear, max_gap=2, fill_edges=false, return_result=true)
        @test isnan(res_fred.data.data[1, lead_col])
        @test sum(res_fred.n_imputed) + sum(res_fred.n_remaining_nan) == n_orig_nan
        obs_fred = isfinite.(fred.data)
        @test res_fred.data.data[obs_fred] == fred.data[obs_fred]

        # :ddcg — zero SingularSystemError and binary dem ∈ {0.0, 1.0}
        ddcg = load_example(:ddcg)
        dem_col = findfirst(==("dem"), ddcg.varnames)
        @test dem_col !== nothing
        res_ddcg = impute_data(ddcg; method=:mc_nnm, return_result=true)
        @test all(isfinite, res_ddcg.data.data)
        @test all(v -> v == 0.0 || v == 1.0, res_ddcg.data.data[:, dem_col])
        obs_ddcg = isfinite.(ddcg.data)
        @test res_ddcg.data.data[obs_ddcg] == ddcg.data[obs_ddcg]

        # :mroz — :pmm and :mice preserve strictly positive wage empirical support
        mroz = load_example(:mroz)
        wage_col = findfirst(==("wage"), mroz.varnames)
        @test wage_col !== nothing
        obs_wages = Set(mroz.data[isfinite.(mroz.data[:, wage_col]), wage_col])
        res_mroz_pmm = impute_data(mroz; method=:pmm, seed=505, return_result=true)
        res_mroz_mice = impute_data(mroz; method=:mice, max_cycles=5, seed=606, return_result=true)
        @test all(isfinite, res_mroz_pmm.data.data)
        @test all(isfinite, res_mroz_mice.data.data)
        @test all(>(0.0), res_mroz_pmm.data.data[:, wage_col])
        @test all(>(0.0), res_mroz_mice.data.data[:, wage_col])
        @test all(v -> v in obs_wages, res_mroz_pmm.data.data[:, wage_col])
        @test all(v -> v in obs_wages, res_mroz_mice.data.data[:, wage_col])
    end

    # =========================================================================
    # Pillar 6: Adversarial Corners, Determinism, Domain Guards & Reporting
    # =========================================================================
    @testset "Validation, isolation, determinism & report" begin
        cs_small = CrossSectionData([1.0 2.0; NaN 4.0; 3.0 6.0; 4.0 8.0])
        ts_small = TimeSeriesData([1.0 2.0; NaN 4.0; 3.0 6.0; 4.0 8.0])
        pd_small = PanelData{Float64}(
            [1.0; NaN; 3.0; 10.0; NaN; 30.0;;], ["x"], Yearly, [1],
            [1, 1, 1, 2, 2, 2], [1, 2, 3, 1, 2, 3], nothing,
            ["a", "b"], 2, 1, 6, true, "", Dict{String,String}(), Symbol[], nothing,
        )

        # Cross-domain & unknown method rejections
        for bad_m in (:locf, :pchip, :kalman_trend, :dfm, :mc_nnm, :panel_em_pca, :bogus)
            @test_throws ArgumentError impute_data(cs_small; method=bad_m)
        end
        @test_throws ArgumentError impute_data(ts_small; method=:panel_em_pca)
        @test_throws ArgumentError impute_data(ts_small; method=:mc_nnm)
        @test_throws ArgumentError impute_data(ts_small; method=:bogus)
        @test_throws ArgumentError impute_data(pd_small; method=:dfm)
        @test_throws ArgumentError impute_data(pd_small; method=:gdfm)
        @test_throws ArgumentError impute_data(cs_small; method=:mean, max_gap=2)
        @test_throws ArgumentError impute_data(ts_small; method=:linear, max_gap=0)
        @test_throws ArgumentError impute_data(cs_small; method=:knn, k=0)
        @test_throws ArgumentError impute_data(cs_small; method=:pmm, k_donors=0)
        @test_throws ArgumentError impute_data(pd_small; method=:mc_nnm, lambda=-1.0)

        # Within-entity isolation for Family A on PanelData
        pd_mut = PanelData{Float64}(
            [1.0; NaN; 3.0; 999.0; NaN; 1001.0;;], ["x"], Yearly, [1],
            [1, 1, 1, 2, 2, 2], [1, 2, 3, 1, 2, 3], nothing,
            ["a", "b"], 2, 1, 6, true, "", Dict{String,String}(), Symbol[], nothing,
        )
        i1 = impute_data(pd_small; method=:linear)
        i2 = impute_data(pd_mut; method=:linear)
        @test i1.data[1:3, 1] == i2.data[1:3, 1]
        @test i1.data[2, 1] ≈ 2.0 atol=1e-12
        @test i2.data[5, 1] ≈ 1000.0 atol=1e-12

        # All-NaN column, Inf normalization, Float32 preservation, vars subsetting
        ts_edge_t = TimeSeriesData(Float32[1.0 Inf NaN; 2.0 4.0 NaN; 3.0 6.0 NaN; 4.0 8.0 NaN];
                                   varnames=["a", "b", "c"])
        res_f32 = impute_data(ts_edge_t; method=:linear, vars=["b"], fill_edges=true, return_result=true)
        @test res_f32 isa ImputationResult{TimeSeriesData{Float32},Float32}
        @test res_f32.data.data[1, 2] ≈ Float32(4.0)
        @test all(isnan, res_f32.data.data[:, 3])
        @test res_f32.n_imputed == [0, 1, 0]

        # Already-complete container returns clean copy with 0 imputed
        ts_clean = TimeSeriesData([1.0 2.0; 3.0 4.0; 5.0 6.0])
        res_clean = impute_data(ts_clean; method=:linear, return_result=true)
        @test res_clean.data isa TimeSeriesData{Float64}
        @test res_clean.data.data == ts_clean.data
        @test res_clean.n_imputed == [0, 0]
        @test !any(res_clean.imputed_mask)

        # preserve_domain=true keeps tcode=5 series strictly positive
        ts_pos = TimeSeriesData([10.0, 1.0, NaN, 1.0, 10.0]; varname="pos", tcode=5)
        imp_pos = impute_data(ts_pos; method=:cubic_spline, preserve_domain=true)
        @test imp_pos.data[3, 1] > 0.0

        # Seed determinism across stochastic methods
        rng = Xoshiro(99)
        cs_det = CrossSectionData(hcat(randn(rng, 40), vcat(fill(NaN, 8), randn(rng, 32)));
                                  varnames=["x", "y"])
        for meth in (:hot_deck, :pmm, :mice)
            a = impute_data(cs_det; method=meth, seed=777)
            b = impute_data(cs_det; method=meth, seed=777)
            @test a.data == b.data
        end

        # Compact show & tri-backend (:text/:latex/:html) report parity with & without missing values
        cbuf = IOBuffer()
        show(IOContext(cbuf, :compact => true), res_f32)
        ctxt = String(take!(cbuf))
        @test occursin("ImputationResult(", ctxt) && occursin("method=:linear", ctxt)
        for backend in (:text, :latex, :html)
            with_display_backend(backend) do
                for (ir_obj, expect_pct) in ((res_f32, true), (res_clean, false))
                    buf = IOBuffer()
                    report(buf, ir_obj)
                    out_str = String(take!(buf))
                    @test occursin("Imputation Result", out_str)
                    @test occursin(":linear", out_str)
                    @test occursin("Yes", out_str)
                    @test !occursin("true", out_str)
                    @test !occursin("false", out_str)
                    @test !occursin("NaN%", out_str)
                    if expect_pct
                        @test occursin("25.0000", out_str)
                    else
                        @test occursin("No missing values encountered.", out_str)
                    end
                    if backend === :latex
                        @test occursin("\\begin{tabular}", out_str)
                    elseif backend === :html
                        @test occursin("<table", out_str)
                    end
                end
            end
        end

        # return_result=false returns raw container D
        @test impute_data(ts_small; method=:linear) isa TimeSeriesData{Float64}
    end
end
