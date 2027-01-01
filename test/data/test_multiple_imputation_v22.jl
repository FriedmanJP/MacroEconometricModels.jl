# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using DataFrames
using Distributions
using LinearAlgebra
using MacroEconometricModels
using Random
using Statistics
using StatsAPI
using Tables
using Test

struct _MIOraModel
    b::Vector{Float64}
    V::Matrix{Float64}
    dr::Float64
    n::Int
    names::Vector{String}
    lin::Bool
end

StatsAPI.coef(m::_MIOraModel) = m.b
StatsAPI.vcov(m::_MIOraModel) = m.V
StatsAPI.coefnames(m::_MIOraModel) = m.names
StatsAPI.dof_residual(m::_MIOraModel) = m.dr
StatsAPI.nobs(m::_MIOraModel) = m.n
StatsAPI.islinear(m::_MIOraModel) = m.lin

@testset "Multiple Imputation, Rubin Pooling & D1 Wald (#1125)" begin

    # =========================================================================
    # Pillar 1: Closed-Form Rubin (1987), Barnard-Rubin (1999) & LRR D1 Oracles
    # =========================================================================
    @testset "Closed-form Barnard-Rubin & LRR D1 oracles" begin
        thetas = [
            [1.0, -0.5],
            [1.4, -0.1],
            [0.8, -0.7],
            [1.6, -0.3],
            [1.2, -0.4],
        ]
        Vs = [
            [0.10 0.02; 0.02 0.20],
            [0.12 0.01; 0.01 0.18],
            [0.09 0.03; 0.03 0.22],
            [0.11 0.02; 0.02 0.19],
            [0.08 0.02; 0.02 0.21],
        ]
        M = length(thetas)
        nu_com = 20.0
        models = [_MIOraModel(thetas[m], Vs[m], nu_com, 25, ["a", "b"], true) for m in 1:M]
        pooled = pool_mi(models; conf_level=0.90)

        theta_mat = reduce(vcat, (t' for t in thetas))
        beta_ref = vec(mean(theta_mat; dims=1))
        W_ref = sum(Vs) / M
        cent = theta_mat .- beta_ref'
        B_ref = (cent' * cent) / (M - 1)
        fac = 1.0 + 1.0 / M
        VT_ref = W_ref + fac * B_ref
        se_ref = sqrt.(diag(VT_ref))

        @test pooled isa MIPooledModel{Float64}
        @test pooled.beta ≈ beta_ref atol = 1e-12
        @test pooled.vcov_within ≈ W_ref atol = 1e-12
        @test pooled.vcov_between ≈ B_ref atol = 1e-12
        @test pooled.vcov_total ≈ VT_ref atol = 1e-12
        @test pooled.se ≈ se_ref atol = 1e-12
        @test pooled.t_stats ≈ beta_ref ./ se_ref atol = 1e-12
        @test pooled.theta_draws ≈ theta_mat atol = 1e-12
        @test pooled.dof_complete == nu_com

        for j in 1:2
            riv_j = fac * B_ref[j, j] / W_ref[j, j]
            lam_j = fac * B_ref[j, j] / VT_ref[j, j]
            nu_M = (M - 1) / (lam_j^2)
            nu_obs = ((nu_com + 1) / (nu_com + 3)) * nu_com * (1 - lam_j)
            nu_tilde = 1.0 / (1.0 / nu_M + 1.0 / nu_obs)
            fmi_j = (riv_j + 2.0 / (nu_tilde + 3.0)) / (riv_j + 1.0)
            crit = quantile(TDist(nu_tilde), 0.95)
            pval = 2.0 * ccdf(TDist(nu_tilde), abs(beta_ref[j] / se_ref[j]))

            @test pooled.riv[j] ≈ riv_j atol = 1e-12
            @test pooled.dof_mi[j] ≈ nu_tilde atol = 1e-12
            @test pooled.dof_mi[j] <= nu_com
            @test pooled.fmi[j] ≈ fmi_j atol = 1e-12
            @test pooled.pvalues[j] ≈ pval atol = 1e-12
            @test pooled.ci_lower[j] ≈ beta_ref[j] - crit * se_ref[j] atol = 1e-12
            @test pooled.ci_upper[j] ≈ beta_ref[j] + crit * se_ref[j] atol = 1e-12
        end

        # Infinite complete-data DoF reduces to Rubin (1987) nu_M; finite nu_M retains EB FMI term
        pooled_inf = pool_mi(models; conf_level=0.95, dof_complete=Inf)
        for j in 1:2
            riv_j = fac * B_ref[j, j] / W_ref[j, j]
            lam_j = fac * B_ref[j, j] / VT_ref[j, j]
            nu_M = (M - 1) / (lam_j^2)
            fmi_eb = (riv_j + 2.0 / (nu_M + 3.0)) / (riv_j + 1.0)
            @test pooled_inf.dof_mi[j] ≈ nu_M atol = 1e-12
            @test pooled_inf.fmi[j] ≈ fmi_eb atol = 1e-12
        end
        # B == 0 && dof_complete == Inf => nu_tilde == Inf, fmi == 0.0 == lam
        same_inf = [_MIOraModel([1.2, -0.4], [0.1 0.0; 0.0 0.2], Inf, 20, ["a", "b"], true) for _ in 1:4]
        p_same_inf = pool_mi(same_inf; conf_level=0.90)
        @test all(isinf, p_same_inf.dof_mi)
        @test all(==(0.0), p_same_inf.riv)
        @test all(==(0.0), p_same_inf.fmi)

        # Identical models => zero between variance, RIV == 0, dof_mi == dof_complete
        same_models = [_MIOraModel([1.2, -0.4], [0.1 0.0; 0.0 0.2], 18.0, 20, ["a", "b"], true) for _ in 1:4]
        p_same = pool_mi(same_models; conf_level=0.90)
        @test maximum(abs.(p_same.vcov_between)) == 0.0
        @test p_same.vcov_total ≈ [0.1 0.0; 0.0 0.2] atol = 1e-12
        @test all(==(0.0), p_same.riv)
        @test all(==(18.0), p_same.dof_mi)
        w_zero = test_wald_mi(p_same, [1, 2])
        @test w_zero.riv_bar == 0.0
        @test w_zero.df2 == 18.0
        @test w_zero.statistic ≈ (1.2^2 / 0.1 + 0.4^2 / 0.2) / 2.0 atol = 1e-12

        # LRR D1 identity: k = 1 => D1 == t_j^2 & riv_bar == riv_j
        w1 = test_wald_mi(pooled, [1.0 0.0], [0.0])
        @test w1 isa MIWaldTestResult{Float64}
        @test w1.df1 == 1
        @test w1.statistic ≈ pooled.t_stats[1]^2 atol = 1e-12
        @test w1.riv_bar ≈ pooled.riv[1] atol = 1e-12
        @test test_wald_mi(pooled, [1]).statistic ≈ w1.statistic atol = 1e-12
        @test test_wald_mi(pooled, [2]).statistic ≈ pooled.t_stats[2]^2 atol = 1e-12

        # LRR D1 multi-parameter t_km = k*(M-1) = 8 > 4 branch + affine invariance
        R2 = [1.0 0.5; 0.0 1.0]
        r2 = [0.2, -0.1]
        w2 = test_wald_mi(pooled, R2, r2)
        d_vec = R2 * beta_ref - r2
        WR = R2 * W_ref * R2'
        BR = R2 * B_ref * R2'
        r1_ref = fac * tr(BR * inv(WR)) / 2.0
        D1_ref = dot(d_vec, inv(WR) * d_vec) / (2.0 * (1.0 + r1_ref))
        t_km = 2.0 * (M - 1)
        nu_lrr = 4.0 + (t_km - 4.0) * (1.0 + (1.0 - 2.0 / t_km) / r1_ref)^2
        lam_bar = r1_ref / (1.0 + r1_ref)
        nu_obs2 = ((nu_com + 1) / (nu_com + 3)) * nu_com * (1.0 - lam_bar)
        nu_w2 = min(nu_com, 1.0 / (1.0 / nu_lrr + 1.0 / nu_obs2))
        @test w2.statistic ≈ D1_ref atol = 1e-12
        @test w2.riv_bar ≈ r1_ref atol = 1e-12
        @test w2.df2 ≈ nu_w2 atol = 1e-12
        @test w2.pvalue ≈ ccdf(FDist(2, nu_w2), D1_ref) atol = 1e-12
        @test StatsAPI.pvalue(w2) == w2.pvalue
        @test StatsAPI.dof(w2) == 2

        A_rot = [2.0 -1.0; 1.0 3.0]
        w2_rot = test_wald_mi(pooled, A_rot * R2, A_rot * r2)
        @test w2_rot.statistic ≈ w2.statistic atol = 1e-11
        @test w2_rot.riv_bar ≈ w2.riv_bar atol = 1e-11
        @test w2_rot.df2 ≈ w2.df2 atol = 1e-11
        @test w2_rot.pvalue ≈ w2.pvalue atol = 1e-11

        # LRR D1 t_km <= 4 branch (M = 3, k = 2 => t_km = 4)
        p_small = pool_mi(models[1:3]; dof_complete=Inf)
        ws = test_wald_mi(p_small, [1.0 0.0; 0.0 1.0])
        rs = ws.riv_bar
        nu_lrr_s = 0.5 * 4.0 * (1.0 + 1.0 / 2.0) * (1.0 + 1.0 / rs)^2
        @test ws.df2 ≈ nu_lrr_s atol = 1e-12
    end

    # =========================================================================
    # Pillar 2: All Stochastic MI Engines, Domain Support & Edge Handling
    # =========================================================================
    @testset "Stochastic MI engines across CrossSection, TimeSeries & Panel" begin
        rng = Xoshiro(2026)

        # Mixed CrossSectionData: continuous + binary {0, 1} + count {0,1,2,...}
        n_cs = 160
        x1 = randn(rng, n_cs)
        x2 = 0.8 .* x1 .+ 0.6 .* randn(rng, n_cs)
        p_bin = 1.0 ./ (1.0 .+ exp.(-(0.2 .+ 1.2 .* x1)))
        bin_col = Float64.(rand(rng, n_cs) .< p_bin)
        cnt_col = Float64.(rand.(Ref(rng), Poisson.(exp.(0.3 .+ 0.4 .* x1))))
        mat_cs = hcat(x1, x2, bin_col, cnt_col)
        miss_x2 = rand(rng, n_cs) .< 0.25
        miss_b = rand(rng, n_cs) .< 0.20
        miss_c = rand(rng, n_cs) .< 0.15
        mat_cs[miss_x2, 2] .= NaN
        mat_cs[miss_b, 3] .= NaN
        mat_cs[miss_c, 4] .= NaN
        cs = CrossSectionData(mat_cs; varnames=["x1", "x2", "bin", "cnt"],
                              obs_labels=["i$i" for i in 1:n_cs],
                              weights=0.5 .+ rand(rng, n_cs))

        for meth in (:auto, :mice, :pmm, :em_mvn, :hot_deck)
            mi = impute_multiple(cs; M=6, method=meth, max_cycles=4, seed=101)
            @test mi isa MultipleImputationData{CrossSectionData{Float64},Float64}
            @test length(mi) == 6 && mi.m == 6
            @test mi.method == (meth === :auto ? :mice : meth)
            @test firstindex(mi) == 1 && lastindex(mi) == 6
            @test length(collect(mi)) == 6
            @test mi[1].obs_labels == cs.obs_labels
            @test mi[1].weights == cs.weights
            for m in 1:6
                @test all(isfinite, mi[m].data)
                @test mi[m].data[.!isnan.(cs.data)] == cs.data[.!isnan.(cs.data)]
                # Domain preservation on binary and count columns
                @test all(v -> v == 0.0 || v == 1.0, mi[m].data[:, 3])
                @test all(v -> v >= 0.0 && isinteger(v), mi[m].data[:, 4])
            end
            # Non-degeneracy: imputations must differ stochastically across m
            imp_stack = hcat((mi[m].data[miss_x2, 2] for m in 1:6)...)
            @test mean(std(imp_stack; dims=2)) > 0.05
        end

        # MICE bayes_linear mode
        mi_bl = impute_multiple(cs; M=5, method=:mice, continuous_method=:bayes_linear,
                                max_cycles=4, seed=102)
        @test all(m -> all(isfinite, mi_bl[m].data), 1:5)
        @test mean(std(hcat((mi_bl[m].data[miss_x2, 2] for m in 1:5)...); dims=2)) > 0.05

        # Complete data returns clean copies with empty mask
        cs_full = CrossSectionData(randn(rng, 20, 3); varnames=["a", "b", "c"])
        mi_full = impute_multiple(cs_full; M=4, method=:mice, seed=5)
        @test !any(mi_full.imputed_mask)
        @test mi_full.converged
        @test all(m -> mi_full[m].data == cs_full.data, 1:4)

        # TimeSeriesData: univariate (:kalman_trend, :kalman_bsm, :kalman_arima) & :dfm
        T_u = 48
        t_idx = collect(1:T_u)
        y_trend = 2.0 .+ 0.3 .* t_idx .+ 0.2 .* cumsum(randn(rng, T_u))
        y_seas = 10.0 .+ 0.1 .* t_idx .+ 2.0 .* sin.(2pi .* t_idx ./ 4.0) .+ 0.15 .* randn(rng, T_u)
        y_trend[[10, 11, 25]] .= NaN
        y_seas[[12, 20, 21, 36]] .= NaN

        ts_u = TimeSeriesData(y_trend; varname="y", frequency=Other)
        mi_kt = impute_multiple(ts_u; M=6, method=:auto, seed=11)
        @test mi_kt.method == :kalman_trend
        @test all(m -> all(isfinite, mi_kt[m].data), 1:6)
        @test mean(std(hcat((mi_kt[m].data[[10, 11, 25], 1] for m in 1:6)...); dims=2)) > 1e-4

        mi_ka = impute_multiple(ts_u; M=5, method=:kalman_arima, p_ar=1, d_ar=1, q_ar=0, seed=12)
        @test mi_ka.method == :kalman_arima
        @test all(m -> all(isfinite, mi_ka[m].data), 1:5)
        @test mi_ka[1].data[.!isnan.(ts_u.data)] == ts_u.data[.!isnan.(ts_u.data)]

        ts_q = TimeSeriesData(y_seas; varname="yq", frequency=Quarterly)
        mi_bsm = impute_multiple(ts_q; M=5, method=:auto, seed=13)
        @test mi_bsm.method == :kalman_bsm
        @test all(m -> all(isfinite, mi_bsm[m].data), 1:5)
        @test mean(std(hcat((mi_bsm[m].data[[12, 20, 21, 36], 1] for m in 1:5)...); dims=2)) > 1e-4

        # Multivariate TS :dfm + fill_edges=false & max_gap=2
        T_m = 60
        f = cumsum(randn(rng, T_m))
        Ym = hcat(f .+ 0.2 .* randn(rng, T_m),
                  0.9 .* f .+ 0.2 .* randn(rng, T_m),
                  -0.7 .* f .+ 0.2 .* randn(rng, T_m))
        Ym[1:3, 1] .= NaN          # leading edge
        Ym[15:18, 2] .= NaN        # gap len 4 > max_gap=2
        Ym[30:31, 3] .= NaN        # gap len 2 <= max_gap=2
        Ym[end-1:end, 1] .= NaN    # trailing ragged edge
        ts_m = TimeSeriesData(Ym; varnames=["y1", "y2", "y3"], frequency=Quarterly)

        mi_dfm = impute_multiple(ts_m; M=5, method=:auto, r=1, p=1, seed=14)
        @test mi_dfm.method == :dfm
        @test all(m -> all(isfinite, mi_dfm[m].data), 1:5)
        @test mi_dfm[1].data[.!isnan.(ts_m.data)] == ts_m.data[.!isnan.(ts_m.data)]
        @test mean(std(hcat((mi_dfm[m].data[30:31, 3] for m in 1:5)...); dims=2)) > 1e-4

        mi_edge = impute_multiple(ts_m; M=4, method=:dfm, r=1, p=1,
                                  fill_edges=false, max_gap=2, seed=15)
        @test all(isnan, mi_edge[1].data[1:3, 1])
        @test all(isnan, mi_edge[1].data[end-1:end, 1])
        @test all(isnan, mi_edge[1].data[15:18, 2])
        @test all(isfinite, mi_edge[1].data[30:31, 3])
        @test !any(mi_edge.imputed_mask[1:3, 1])
        @test all(mi_edge.imputed_mask[30:31, 3])

        # Float32 element-type preservation
        ts_f32 = TimeSeriesData(Float32.(y_trend); varname="y32")
        mi_f32 = impute_multiple(ts_f32; M=3, method=:kalman_trend, seed=16)
        @test mi_f32 isa MultipleImputationData{TimeSeriesData{Float32},Float32}

        # Single-variable :dfm routes cleanly to :kalman_trend
        mi_dfm1 = impute_multiple(ts_u; M=4, method=:dfm, seed=17)
        @test all(m -> all(isfinite, mi_dfm1[m].data), 1:4)

        # :dfm tcode_transform=true vs false on trending tcode=[5,5,5] series
        g_pos = exp.(cumsum(0.01 .+ 0.02 .* randn(rng, T_m))) .* 100.0
        Yp_tc = hcat(g_pos,
                     g_pos .* exp.(0.01 .* randn(rng, T_m)),
                     g_pos .* exp.(0.01 .* randn(rng, T_m)))
        Yp_tc[20:21, 1] .= NaN
        Yp_tc[end-1:end, 2] .= NaN
        ts_tc = TimeSeriesData(Yp_tc; varnames=["g1", "g2", "g3"],
                               frequency=Quarterly, tcode=[5, 5, 5])
        mi_tc_on = impute_multiple(ts_tc; M=5, method=:dfm, r=1, p=1,
                                   tcode_transform=true, seed=19)
        mi_tc_off = impute_multiple(ts_tc; M=5, method=:dfm, r=1, p=1,
                                    tcode_transform=false, seed=19)
        @test all(m -> all(>(0.0), mi_tc_on[m].data), 1:5)
        @test all(m -> all(isfinite, mi_tc_on[m].data), 1:5)
        @test mi_tc_on[1].data[.!isnan.(ts_tc.data)] == ts_tc.data[.!isnan.(ts_tc.data)]
        @test !isequal(mi_tc_on[1].data[20:21, 1], mi_tc_off[1].data[20:21, 1])

        # PanelData: :mc_nnm_boot low-rank noiseless recovery & stochasticity
        G, Tp = 12, 20
        alpha_p = randn(rng, G)
        gamma_p = randn(rng, Tp)
        u_p = randn(rng, G)
        v_p = randn(rng, Tp)
        Yp_true = alpha_p .+ gamma_p' .+ u_p * v_p'
        Yp = copy(Yp_true)
        Yp[2, 5] = NaN; Yp[7, 12] = NaN; Yp[10, 18] = NaN
        df_p = DataFrame(
            id=repeat(1:G; inner=Tp),
            t=repeat(1:Tp; outer=G),
            y=vec(Yp'),
            x=randn(rng, G * Tp),
        )
        pd = xtset(df_p, :id, :t; frequency=Yearly)
        mi_mc = impute_multiple(pd; M=6, method=:auto, seed=18)
        @test mi_mc.method == :mc_nnm_boot
        @test all(m -> all(isfinite, mi_mc[m].data), 1:6)
        @test mi_mc[1].data[.!isnan.(pd.data)] == pd.data[.!isnan.(pd.data)]
        miss_rows = findall(isnan, pd.data[:, 1])
        @test all(k -> abs(mean(mi_mc[m].data[k, 1] for m in 1:6) - Yp_true[pd.group_id[k], pd.time_id[k]]) < 0.25, miss_rows)

        # Real :mroz support preservation (wage > 0, inlf in {0, 1})
        mroz = load_example(:mroz)
        mi_mroz = impute_multiple(mroz; M=5, method=:mice, max_cycles=4, seed=2025)
        w_col = findfirst(==("wage"), mroz.varnames)
        inlf_col = findfirst(==("inlf"), mroz.varnames)
        miss_w = isnan.(mroz.data[:, w_col])
        @test count(miss_w) == 325
        for m in 1:5
            @test all(>(0.0), mi_mroz[m].data[miss_w, w_col])
            @test all(v -> v == 0.0 || v == 1.0, mi_mroz[m].data[:, inlf_col])
        end
        # Variance preservation vs mean imputation across all draws
        mean_imp_w = copy(mroz.data[:, w_col])
        mean_imp_w[miss_w] .= mean(mean_imp_w[.!miss_w])
        @test all(m -> std(mi_mroz[m].data[:, w_col]) > std(mean_imp_w), 1:5)
        @test all(m -> std(mi_mroz[m].data[miss_w, w_col]) > 0.8, 1:5)
    end

    # =========================================================================
    # Pillar 3: Validation, Error Paths & Cross-Domain Guards
    # =========================================================================
    @testset "Validation and error guards" begin
        rng = Xoshiro(99)
        cs = CrossSectionData(randn(rng, 20, 2); varnames=["a", "b"])
        ts = TimeSeriesData(randn(rng, 20, 2); varnames=["a", "b"])
        @test_throws ArgumentError impute_multiple(cs; M=1)
        @test_throws ArgumentError impute_multiple(cs; M=4, method=:bogus)
        @test_throws ArgumentError impute_multiple(cs; M=4, method=:kalman_trend)
        @test_throws ArgumentError impute_multiple(cs; M=4, method=:dfm)
        @test_throws ArgumentError impute_multiple(cs; M=4, method=:mc_nnm_boot)
        @test_throws ArgumentError impute_multiple(ts; M=4, method=:mc_nnm_boot)
        @test_throws ArgumentError impute_multiple(cs; M=4, max_cycles=0)
        @test_throws ArgumentError impute_multiple(cs; M=4, k_donors=0)
        @test_throws ArgumentError impute_multiple(cs; M=4, continuous_method=:bad)
        @test_throws DataValidationError impute_multiple(CrossSectionData([1.0 Inf; 2.0 3.0]))

        m1 = _MIOraModel([1.0, 2.0], [0.1 0.0; 0.0 0.2], 10.0, 12, ["a", "b"], true)
        m2 = _MIOraModel([1.0], reshape([0.1], 1, 1), 10.0, 12, ["a"], true)
        @test_throws ArgumentError pool_mi([m1])
        @test_throws ArgumentError pool_mi([m1, m2])
        p = pool_mi([m1, m1])
        @test_throws ArgumentError test_wald_mi(p, [1.0 2.0; 2.0 4.0]) # rank-deficient
        @test_throws ArgumentError test_wald_mi(p, [1.0 2.0 3.0])       # wrong cols
        @test_throws ArgumentError test_wald_mi(p, [1, 1])              # duplicate idx
        @test_throws ArgumentError test_wald_mi(p, [3])                 # out of bounds
    end

    # =========================================================================
    # Pillar 4: Universal Cross-Estimator Pooling, StatsAPI, Tables & report()
    # =========================================================================
    @testset "Universal pooling, StatsAPI, Tables & reporting" begin
        rng = Xoshiro(314)
        n = 120
        x1 = randn(rng, n)
        x2 = 0.5 .* x1 .+ randn(rng, n)
        y = 1.0 .+ 1.2 .* x1 .- 0.8 .* x2 .+ 0.7 .* randn(rng, n)
        y_bin = Float64.(1.0 ./ (1.0 .+ exp.(-(0.2 .+ 1.1 .* x1 .- 0.7 .* x2))) .> rand(rng, n))
        mat = hcat(y, y_bin, x1, x2)
        mat[rand(rng, n) .< 0.2, 1] .= NaN
        mat[rand(rng, n) .< 0.15, 2] .= NaN
        mat[rand(rng, n) .< 0.15, 4] .= NaN
        cs = CrossSectionData(mat; varnames=["y", "ybin", "x1", "x2"])
        mi_cs = impute_multiple(cs; M=6, method=:mice, max_cycles=4, seed=314)

        p_reg = pool_mi(mi_cs) do d
            estimate_reg(d[:, :y], hcat(ones(nobs(d)), Matrix(d[:, [:x1, :x2]])))
        end
        @test p_reg.model_type == "RegModel"
        @test StatsAPI.coef(p_reg) == p_reg.beta
        @test StatsAPI.vcov(p_reg) == p_reg.vcov_total
        @test StatsAPI.stderror(p_reg) == p_reg.se
        @test StatsAPI.coefnames(p_reg) == p_reg.coefnames
        @test StatsAPI.nobs(p_reg) == n
        @test StatsAPI.dof(p_reg) == 3
        @test StatsAPI.dof_residual(p_reg) == p_reg.dof_complete
        @test StatsAPI.islinear(p_reg)
        @test StatsAPI.pvalue(p_reg) == p_reg.pvalues
        ci95 = StatsAPI.confint(p_reg; level=0.95)
        @test all(ci95[:, 1] .< p_reg.ci_lower) && all(ci95[:, 2] .> p_reg.ci_upper)
        @test StatsAPI.coeftable(p_reg) isa ModelCoefTable
        @test Tables.istable(typeof(p_reg))
        df_p = DataFrame(p_reg)
        @test nrow(df_p) == 3 && :riv in propertynames(df_p) && :fmi in propertynames(df_p)

        # LogitModel pooling (binary preserved by :mice)
        p_logit = pool_mi(mi_cs) do d
            estimate_logit(d[:, :ybin], hcat(ones(nobs(d)), Matrix(d[:, [:x1, :x2]])))
        end
        @test p_logit.model_type == "LogitModel"
        @test !StatsAPI.islinear(p_logit)
        @test all(isfinite, p_logit.beta) && all(>(0.0), p_logit.se)

        # PanelRegModel pooling
        G, Tp = 15, 10
        id_p = repeat(1:G; inner=Tp)
        t_p = repeat(1:Tp; outer=G)
        xp = randn(rng, G * Tp)
        yp = repeat(randn(rng, G); inner=Tp) .+ 1.5 .* xp .+ 0.4 .* randn(rng, G * Tp)
        xp[rand(rng, G * Tp) .< 0.15] .= NaN
        pd = xtset(DataFrame(id=id_p, t=t_p, y=yp, x=xp), :id, :t; frequency=Yearly)
        mi_pd = impute_multiple(pd; M=4, method=:mc_nnm_boot, seed=315)
        p_xt = pool_mi(d -> estimate_panel_reg(d, :y, [:x]; model=:fe), mi_pd)
        @test p_xt.model_type == "PanelRegModel"
        @test abs(p_xt.beta[1] - 1.5) < 0.35

        # VARModel pooling (matrix coef flattened cleanly)
        Tv = 60
        Yv = zeros(Tv, 2)
        for t in 2:Tv
            Yv[t, 1] = 0.5 * Yv[t - 1, 1] + 0.1 * Yv[t - 1, 2] + 0.4 * randn(rng)
            Yv[t, 2] = -0.1 * Yv[t - 1, 1] + 0.4 * Yv[t - 1, 2] + 0.4 * randn(rng)
        end
        Yv[[12, 30], 1] .= NaN; Yv[[20, 45], 2] .= NaN
        ts_v = TimeSeriesData(Yv; varnames=["v1", "v2"], frequency=Quarterly)
        mi_v = impute_multiple(ts_v; M=4, method=:dfm, r=1, p=1, seed=316)
        p_var = pool_mi(d -> estimate_var(d.data, 1), mi_v)
        @test p_var.model_type == "VARModel"
        @test length(p_var.beta) == 6 # 2 equations × (const + 2 lags)
        @test all(isfinite, p_var.se)

        # Two-tier fixed-decimal show & report formatting
        w_reg = test_wald_mi(p_reg, [2, 3])
        for obj in (mi_cs, p_reg, w_reg)
            s_cmp = sprint(show, obj; context=:compact => true)
            s_rpt = sprint(report, obj)
            @test !isempty(s_cmp) && !isempty(s_rpt)
        end
        s_mi_repro = sprint((io, x) -> report(io, x; repro=true), mi_cs)
        @test occursin("Reproducibility:", s_mi_repro)
        s_p = sprint(report, p_reg)
        @test occursin("RIV", s_p) && occursin("FMI", s_p)
        s_w = sprint(report, w_reg)
        @test occursin("D₁", s_w)
    end

    # =========================================================================
    # Pillar 5: Reproducibility (1T == NT & reproduce())
    # =========================================================================
    @testset "1T == NT reproducibility and reproduce()" begin
        rng = Xoshiro(777)
        mat = randn(rng, 80, 3)
        mat[rand(rng, 80) .< 0.2, 2] .= NaN
        cs = CrossSectionData(mat; varnames=["x1", "x2", "x3"])

        mi_t = impute_multiple(cs; M=8, method=:mice, max_cycles=4, seed=1234, threaded=true)
        mi_s = impute_multiple(cs; M=8, method=:mice, max_cycles=4, seed=1234, threaded=false)
        for m in 1:8
            @test isequal(mi_t[m].data, mi_s[m].data)
        end
        @test isequal(mi_t.imputed_mask, mi_s.imputed_mask)
        @test reproduce(mi_t).matched === true
        @test reproduce(mi_t, cs).matched === true

        cs_alt = CrossSectionData(mat .+ 0.1; varnames=["x1", "x2", "x3"])
        @test reproduce(mi_t, cs_alt).matched === false

        mi_ns = impute_multiple(cs; M=4, method=:mice, max_cycles=2, rng=Xoshiro(11))
        @test reproduce(mi_ns).matched === missing

        # em_mvn 1T == NT
        mi_et = impute_multiple(cs; M=6, method=:em_mvn, max_cycles=6, seed=555, threaded=true)
        mi_es = impute_multiple(cs; M=6, method=:em_mvn, max_cycles=6, seed=555, threaded=false)
        for m in 1:6
            @test isequal(mi_et[m].data, mi_es[m].data)
        end
        @test reproduce(mi_et).matched === true

        # hot_deck 1T == NT (multi-column varying missing counts; Core.Box regression guard)
        mat_hd = randn(rng, 100, 3)
        mat_hd[rand(rng, 100) .< 0.35, 1] .= NaN
        mat_hd[rand(rng, 100) .< 0.15, 2] .= NaN
        mat_hd[rand(rng, 100) .< 0.25, 3] .= NaN
        cs_hd = CrossSectionData(mat_hd; varnames=["h1", "h2", "h3"])
        mi_ht = impute_multiple(cs_hd; M=12, method=:hot_deck, seed=888, threaded=true)
        mi_hs = impute_multiple(cs_hd; M=12, method=:hot_deck, seed=888, threaded=false)
        for m in 1:12
            @test isequal(mi_ht[m].data, mi_hs[m].data)
        end
        @test reproduce(mi_ht).matched === true

        # dfm 1T == NT forwarding threaded to kalman_simulation_smoother
        Ym_r = randn(rng, 40, 3)
        Ym_r[[10, 25], 2] .= NaN
        ts_r = TimeSeriesData(Ym_r; varnames=["a", "b", "c"], frequency=Quarterly)
        mi_dt = impute_multiple(ts_r; M=6, method=:dfm, r=1, p=1, seed=666, threaded=true)
        mi_ds = impute_multiple(ts_r; M=6, method=:dfm, r=1, p=1, seed=666, threaded=false)
        for m in 1:6
            @test isequal(mi_dt[m].data, mi_ds[m].data)
        end
        @test reproduce(mi_dt).matched === true
    end

    # =========================================================================
    # Pillar 6: Monte Carlo MAR Regression Coverage & D1 Size/Power (R = 120)
    # =========================================================================
    @testset "MAR regression coverage calibration & D1 size/power" begin
        rng = Xoshiro(202612)
        R_mc = 120
        n_mc = 180
        beta_true = [1.0, 1.5, -1.0]
        covered_mi = 0
        covered_mean = 0
        d1_rej_null = 0
        d1_rej_alt = 0
        z90 = quantile(Normal(), 0.95)

        for r in 1:R_mc
            x1 = randn(rng, n_mc)
            x2 = 0.5 .* x1 .+ sqrt(0.75) .* randn(rng, n_mc)
            y = beta_true[1] .+ beta_true[2] .* x1 .+ beta_true[3] .* x2 .+ randn(rng, n_mc)
            # ~38% MAR missingness in y depending on observed x1
            p_miss = 1.0 ./ (1.0 .+ exp.(-(-0.5 .+ 0.9 .* x1)))
            miss_y = rand(rng, n_mc) .< p_miss
            y_obs = copy(y)
            y_obs[miss_y] .= NaN

            # Naive single mean imputation CI on beta_1
            y_mean = copy(y_obs)
            y_mean[miss_y] .= mean(y_obs[.!miss_y])
            X_mc = hcat(ones(n_mc), x1, x2)
            reg_mean = estimate_reg(y_mean, X_mc; cov_type=:ols)
            se_m = stderror(reg_mean)[2]
            if (reg_mean.beta[2] - z90 * se_m) <= beta_true[2] <= (reg_mean.beta[2] + z90 * se_m)
                covered_mean += 1
            end

            # Multiple imputation + Barnard-Rubin pooling
            cs_mc = CrossSectionData(hcat(y_obs, x1, x2); varnames=["y", "x1", "x2"])
            mi_mc = impute_multiple(cs_mc; M=12, method=:mice,
                                    continuous_method=:bayes_linear, max_cycles=2,
                                    seed=10_000 + r, threaded=false)
            pooled_mc = pool_mi(mi_mc) do d
                estimate_reg(d[:, :y], hcat(ones(nobs(d)), Matrix(d[:, [:x1, :x2]])); cov_type=:ols)
            end
            if pooled_mc.ci_lower[2] <= beta_true[2] <= pooled_mc.ci_upper[2]
                covered_mi += 1
            end
            w_null = test_wald_mi(pooled_mc, [0.0 1.0 0.0; 0.0 0.0 1.0], beta_true[2:3])
            w_null.pvalue < 0.05 && (d1_rej_null += 1)
            w_alt = test_wald_mi(pooled_mc, [2, 3])
            w_alt.pvalue < 0.05 && (d1_rej_alt += 1)
        end

        cov_mi = covered_mi / R_mc
        cov_mean = covered_mean / R_mc
        size_d1 = d1_rej_null / R_mc
        power_d1 = d1_rej_alt / R_mc

        @test 0.83 <= cov_mi <= 0.96
        @test cov_mean < 0.55
        @test 0.008 <= size_d1 <= 0.13
        @test power_d1 >= 0.95
    end

    # =========================================================================
    # Pillar 7 (#1178): Soft-Impute SVT DoF Calibration (CST 2013 Theorem 1)
    # =========================================================================
    @testset "Soft-impute SVT DoF calibration (#1178)" begin
        svt_df = MacroEconometricModels._mi_svt_df
        si_sv = MacroEconometricModels._mi_soft_impute_2way_sv
        si_5 = MacroEconometricModels._mi_soft_impute_2way

        # Pillar 1: Exact Candès-Sing-Long-Trzasko (2013) Theorem 1 analytical cases
        @test svt_df(Float64[], 1.0, 4, 6) == 0.0
        @test svt_df([4.0, 2.0, 1.0], 0.0, 4, 6) == 24.0
        @test svt_df([3.0, 2.0, 1.0], 3.0, 4, 6) == 0.0
        @test svt_df([3.0, 2.0, 1.0], 5.0, 4, 6) == 0.0
        # Single nonzero singular value on 4×6: 1 + 2*(5/10) + 3*2*(50/100) = 5.0 < hard-rank 9.0
        @test isapprox(svt_df([10.0, 0.0, 0.0, 0.0], 5.0, 4, 6), 5.0; atol=1e-12)
        @test svt_df([10.0, 0.0, 0.0, 0.0], 5.0, 4, 6) < 1.0 * (4 + 6 - 1)
        # Degenerate equal singular values [4, 4, 0], tau=2 on 3×3: 2 + 2*(1 - 2/8) + 2*2*(8/16) = 5.5
        @test isapprox(svt_df([4.0, 4.0, 0.0], 2.0, 3, 3), 5.5; atol=1e-12)
        # High-SNR exact rank-2 limit on 8×6: 2*(8 + 6 - 2) = 24.0
        @test isapprox(svt_df([1e6, 5e5, 0.0, 0.0, 0.0, 0.0], 1.0, 8, 6), 24.0; atol=1e-3)
        # Rectangular orientation symmetry & strict monotonicity in tau
        sv_t = [8.0, 5.0, 2.5, 1.0]
        @test isapprox(svt_df(sv_t, 1.5, 4, 7), svt_df(sv_t, 1.5, 7, 4); atol=1e-12)
        @test svt_df(sv_t, 0.5, 4, 7) > svt_df(sv_t, 2.0, 4, 7) > svt_df(sv_t, 5.0, 4, 7)

        # Pillar 2: Scale invariance & backward-compatible 5-tuple wrapper
        @test isapprox(svt_df(100.0 .* sv_t, 150.0, 4, 7), svt_df(sv_t, 1.5, 4, 7); atol=1e-12)
        rng = Xoshiro(1178)
        Ym_t = randn(rng, 8, 6)
        Wm_t = Float64.(rand(rng, 8, 6) .> 0.2)
        res7 = si_sv(Ym_t, Wm_t, 1.5; max_iter=40, tol=1e-6)
        res5 = si_5(Ym_t, Wm_t, 1.5; max_iter=40, tol=1e-6)
        @test length(res7) == 7
        @test length(res5) == 5
        for k in 1:5
            @test isequal(res5[k], res7[k])
        end

        # Pillar 3: High-penalty overshrink & small-n_obs fallback (no sqrt(n_obs) explosion)
        Gs, Ts = 5, 5
        ids_s = repeat(1:Gs; inner=Ts)
        ts_s = repeat(1:Ts; outer=Gs)
        ys_s = randn(rng, Gs * Ts)
        # Leave only 10 observed entries so n_obs <= G + T - 1 + df_svt triggers fallback=1.0
        ys_s[1:15] .= NaN
        pd_s = xtset(DataFrame(id=ids_s, t=ts_s, y=ys_s), :id, :t; frequency=Yearly)
        mi_s = impute_multiple(pd_s; M=6, method=:mc_nnm_boot, lambda=500.0, seed=11781)
        @test all(m -> all(isfinite, mi_s[m].data), 1:6)
        miss_s = isnan.(ys_s)
        btw_s = mean([std([mi_s[m].data[i, 1] for m in 1:6]) for i in findall(miss_s)])
        @test btw_s < 2.5

        # Pillar 4: Compact deterministic MC calibration on 12×12 rank-1 panel (20% MCAR)
        G_mc, T_mc, M_mc, R_mc = 12, 12, 8, 20
        u_f = range(-1.0, 1.0; length=G_mc) |> collect
        v_f = range(-1.0, 1.0; length=T_mc) |> collect
        alpha_f = 0.5 .* randn(rng, G_mc)
        gamma_f = 0.5 .* randn(rng, T_mc)
        signal_f = [alpha_f[i] + gamma_f[t] + 1.5 * u_f[i] * v_f[t] for i in 1:G_mc, t in 1:T_mc]
        id_mc = repeat(1:G_mc; inner=T_mc)
        t_mc = repeat(1:T_mc; outer=G_mc)
        btw_sds = zeros(R_mc)
        ests = zeros(R_mc)
        ses = zeros(R_mc)
        for r in 1:R_mc
            Y_r = signal_f .+ randn(rng, G_mc, T_mc)
            y_vec = vec(permutedims(Y_r))
            miss_r = rand(rng, G_mc * T_mc) .< 0.20
            count(miss_r) < 3 && (miss_r[1:5] .= true)
            y_obs = copy(y_vec)
            y_obs[miss_r] .= NaN
            pd_r = xtset(DataFrame(id=id_mc, t=t_mc, y=y_obs), :id, :t; frequency=Yearly)
            mi_r = impute_multiple(pd_r; M=M_mc, method=:mc_nnm_boot, seed=20_000 + r, threaded=false)
            miss_idx = findall(miss_r)
            btw_sds[r] = mean([std([mi_r[m].data[i, 1] for m in 1:M_mc]) for i in miss_idx])
            pooled_r = pool_mi(mi_r) do d
                ym = d.data[miss_idx, 1]
                nm = length(ym)
                _MIOraModel([mean(ym)], reshape([var(ym) / nm], 1, 1), Float64(nm - 1), nm, ["mu_mis"], true)
            end
            ests[r] = pooled_r.beta[1] - mean(y_vec[miss_idx])
            ses[r] = pooled_r.se[1]
        end
        mean_btw_sd = mean(btw_sds)
        se_ratio = mean(ses) / std(ests)
        @test 0.50 < mean_btw_sd < 1.90
        @test 0.65 <= se_ratio <= 1.50
    end
end
