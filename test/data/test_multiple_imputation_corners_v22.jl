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

struct _MIMinModel
    b::Vector{Float64}
    V::Matrix{Float64}
end

StatsAPI.coef(m::_MIMinModel) = m.b
StatsAPI.vcov(m::_MIMinModel) = m.V

struct _MIOraCornerModel
    b::Vector{Float64}
    V::Matrix{Float64}
    dr::Float64
    n::Int
    names::Vector{String}
    lin::Bool
end

StatsAPI.coef(m::_MIOraCornerModel) = m.b
StatsAPI.vcov(m::_MIOraCornerModel) = m.V
StatsAPI.coefnames(m::_MIOraCornerModel) = m.names
StatsAPI.dof_residual(m::_MIOraCornerModel) = m.dr
StatsAPI.nobs(m::_MIOraCornerModel) = m.n
StatsAPI.islinear(m::_MIOraCornerModel) = m.lin

@testset "Multiple Imputation Corners, Tcode Inversion & Pooling Contracts (#1125)" begin

    # =========================================================================
    # 1. Domain Metadata, Seasonal Periods, Var Resolution & LA Fallbacks
    # =========================================================================
    @testset "Domain metadata, var resolution and linear algebra fallbacks" begin
        rng = Xoshiro(2201)
        @test MacroEconometricModels._mi_seasonal_period(Monthly) == 12
        @test MacroEconometricModels._mi_seasonal_period(Quarterly) == 4
        @test MacroEconometricModels._mi_seasonal_period(SemiAnnual) == 2
        @test MacroEconometricModels._mi_seasonal_period(Weekly) == 52
        @test MacroEconometricModels._mi_seasonal_period(Daily) == 252
        @test MacroEconometricModels._mi_seasonal_period(Yearly) == 1

        # Binary, negative-integer, and non-negative integer detection + clamping
        @test !MacroEconometricModels._mi_is_binary_col([0.0, 1.0, Inf])
        @test !MacroEconometricModels._mi_is_binary_col([0.0, 2.0])
        @test MacroEconometricModels._mi_is_binary_col([0.0, NaN, 1.0])
        @test MacroEconometricModels._mi_is_integer_col([-3.0, -1.0, 2.0, NaN])
        @test !MacroEconometricModels._mi_is_nonneg_int_col([-3.0, -1.0, 2.0, NaN])
        @test !MacroEconometricModels._mi_is_integer_col([1.0, 2.5, 3.0])

        orig_d = [10.0, NaN, NaN, 20.0]
        imp_d = [999.0, -4.2, 3.7, 999.0]
        MacroEconometricModels._mi_apply_domain!(imp_d, orig_d, 4, false, false, false, 0.25)
        @test imp_d[1] == 10.0 && imp_d[4] == 20.0
        @test imp_d[2] == 0.25 && imp_d[3] == 3.7

        imp_neg = [1.0, -2.6, 3.4, 2.0]
        MacroEconometricModels._mi_apply_domain!(imp_neg, [-1.0, NaN, NaN, 2.0], 1, false, true, false, 1.0)
        @test imp_neg == [-1.0, -3.0, 3.0, 2.0]

        # _mi_resolve_var_indices: Symbol, Integer, String, duplicates, empty
        cs_v = CrossSectionData(randn(rng, 10, 3); varnames=["a", "b", "c"])
        @test MacroEconometricModels._mi_resolve_var_indices(cs_v, :b) == [2]
        @test MacroEconometricModels._mi_resolve_var_indices(cs_v, 3) == [3]
        @test MacroEconometricModels._mi_resolve_var_indices(cs_v, "a") == [1]
        @test MacroEconometricModels._mi_resolve_var_indices(cs_v, [:b, :b, :a]) == [2, 1]
        @test_throws ArgumentError MacroEconometricModels._mi_resolve_var_indices(cs_v, Symbol[])
        @test_throws ArgumentError MacroEconometricModels._mi_resolve_var_indices(cs_v, [:missing_var])

        # Short quarterly TS auto-routes to :kalman_trend (T < 2*s = 8)
        ts_short_q = TimeSeriesData([1.0, 2.6, NaN, 2.9, 5.4, 4.8]; varname="q", frequency=Quarterly)
        mi_sq = impute_multiple(ts_short_q; M=3, method=:auto, seed=11)
        @test mi_sq.method == :kalman_trend
        @test all(m -> mi_sq[m].data[[1, 2, 4, 5, 6], 1] == ts_short_q.data[[1, 2, 4, 5, 6], 1], 1:3)
        @test std([mi_sq[m].data[3, 1] for m in 1:3]) > 0.0

        # Zero-dim and singular/indefinite LA helpers + ABB/PMM/ridge corners
        @test size(MacroEconometricModels._mi_safe_psd_sqrt(zeros(0, 0))) == (0, 0)
        @test size(MacroEconometricModels._mi_safe_inv_sym(zeros(0, 0))) == (0, 0)
        @test isempty(MacroEconometricModels._mi_draw_mvn(rng, Float64[], zeros(0, 0)))
        S_indef = [-1.0 0.0; 0.0 -2.0]
        S_inv = MacroEconometricModels._mi_safe_inv_sym(S_indef; ridge=0.0)
        @test S_inv * S_indef ≈ Matrix{Float64}(I, 2, 2) atol = 1e-10
        @test isempty(MacroEconometricModels._mi_abb_draw(rng, [1.0, 2.0], 0))
        @test MacroEconometricModels._mi_abb_draw(rng, Float64[], 3) == zeros(3)
        @test isempty(MacroEconometricModels._mi_pmm_match(rng, [1.0], Float64[], [1.0], 2))
        @test MacroEconometricModels._mi_pmm_match(rng, Float64[], [1.0, 2.0], Float64[], 2) == zeros(2)
        const_match = MacroEconometricModels._mi_pmm_match(rng, fill(2.0, 4), [2.0, 2.0], [3.0, 5.0, 7.0, 9.0], 2)
        @test all(v -> v in (3.0, 5.0, 7.0, 9.0), const_match)

        # Ridge bayes: wide (n <= p) posterior formula & exact noiseless (rss <= 1e-24 at ridge=0.0)
        Z_wide = [1.0 0.2 -0.1 0.5; 1.0 -0.3 0.4 -0.2; 1.0 0.6 0.1 0.3]
        y_noiseless = Z_wide * [1.0, 2.0, -1.0, 0.5]
        rng_state = copy(rng)
        b_hat, b_star, s2_star = MacroEconometricModels._mi_ridge_bayes_linear(rng, Z_wide, y_noiseless)
        ZtZ_w = Z_wide' * Z_wide
        ds_w = max(mean(abs.(diag(ZtZ_w))), 1.0)
        lam_w = 1e-2 * ds_w
        A_w = ZtZ_w + Diagonal([min(lam_w, 1e-10 * ds_w); fill(lam_w, 3)])
        b_ref = A_w \ (Z_wide' * y_noiseless)
        rss_w = sum(abs2, y_noiseless .- Z_wide * b_ref)
        s2_ref, b_star_ref = let rng = rng_state
            s2_d = rss_w / rand(rng, Chisq(1.0))
            L_w = MacroEconometricModels._mi_safe_psd_sqrt(Matrix(inv(cholesky(Symmetric(A_w)))))
            (s2_d, b_ref .+ sqrt(s2_d) .* (L_w * randn(rng, 4)))
        end
        @test b_hat ≈ b_ref atol = 1e-12
        @test s2_star ≈ s2_ref rtol = 1e-12
        @test b_star ≈ b_star_ref atol = 1e-12
        Z_exact = [1.0 -1.0; 1.0 0.0; 1.0 1.0; 1.0 2.0]
        y_exact = [1.0, 3.0, 5.0, 7.0]
        rng_state2 = copy(rng)
        bh_ex, bs_ex, s2_ex = MacroEconometricModels._mi_ridge_bayes_linear(rng, Z_exact, y_exact)
        ZtZ_e = Z_exact' * Z_exact
        ds_e = max(mean(abs.(diag(ZtZ_e))), 1.0)
        lam_e = 1e-6 * ds_e
        A_e = ZtZ_e + Diagonal([min(lam_e, 1e-10 * ds_e); lam_e])
        bh_e_ref = A_e \ (Z_exact' * y_exact)
        rss_e = sum(abs2, y_exact .- Z_exact * bh_e_ref)
        s2_e_ref = let rng = rng_state2
            rss_e / rand(rng, Chisq(2.0))
        end
        @test bh_ex ≈ bh_e_ref atol = 1e-12
        @test s2_ex ≈ s2_e_ref rtol = 1e-7
        @test bs_ex != bh_ex
        bh_z, bs_z, s2_zero = MacroEconometricModels._mi_ridge_bayes_linear(rng, Z_exact, y_exact; ridge=0.0)
        @test bh_z ≈ [3.0, 2.0] atol = 1e-12
        @test s2_zero == 0.0
        @test bs_z == bh_z

        # Logit & Poisson step-clamping corners (quasi-separated binary & skewed counts)
        z_sep = hcat(ones(20), collect(range(-10.0, 10.0; length=20)))
        y_sep = Float64[i > 10 ? 1.0 : 0.0 for i in 1:20]
        d_logit = MacroEconometricModels._mi_logit_bayes_draw(rng, z_sep, y_sep, z_sep[1:4, :])
        @test length(d_logit) == 4 && all(v -> v == 0.0 || v == 1.0, d_logit)
        y_pois = Float64[i > 14 ? 40.0 : 0.0 for i in 1:20]
        d_pois = MacroEconometricModels._mi_poisson_pmm_draw(rng, z_sep, y_pois, z_sep[1:4, :]; k_donors=3)
        @test length(d_pois) == 4 && all(v -> v in y_pois, d_pois)
    end

    # =========================================================================
    # 2. _mi_mice_one, _mi_em_mvn_fit & _mi_da_mvn_one Adversarial Corners
    # =========================================================================
    @testset "MICE, EM-MVN and _mi_da_mvn_one corner paths" begin
        rng = Xoshiro(2202)

        # _mi_em_mvn_fit on all-NaN matrix and max_iter=1 non-convergence
        mu_na, S_na, conv_na, it_na = MacroEconometricModels._mi_em_mvn_fit(fill(NaN, 4, 2))
        @test conv_na && it_na == 0 && mu_na == zeros(2) && S_na == Matrix{Float64}(I, 2, 2)

        X_nc = randn(rng, 20, 3)
        X_nc[1:5, 2] .= NaN
        X_nc[6, :] .= NaN # all-missing row inside EM
        _, _, conv_1, it_1 = MacroEconometricModels._mi_em_mvn_fit(X_nc; max_iter=1, tol=1e-12)
        @test !conv_1 && it_1 == 1

        # _mi_da_mvn_one: all-NaN col, constant col, single-obs col, all-missing row,
        # near-collinear pair, binary/neg-int/log-positive domain preservation, n <= Ka+2
        X_da = [
            1.0  2.0  3.0  NaN  5.0  4.0  0.0  -2.0  10.0;
            NaN  NaN  NaN  NaN  NaN  NaN  NaN   NaN   NaN; # all-missing row
            2.0  4.0  6.0  NaN  5.0  NaN  1.0   0.0  20.0;
            3.0  6.0  9.0  NaN  5.0  NaN  0.0   3.0  NaN;
            4.0  8.0 12.0  NaN  5.0  NaN  1.0  NaN   40.0;
            5.0 10.0 15.0  NaN  5.0  NaN  NaN  -1.0  50.0;
        ]
        # n = 6, active_cols = [1, 2, 3, 7, 8, 9] (Ka = 6 => n <= Ka + 2 bootstrap P-step!)
        cs_da = CrossSectionData(X_da; varnames=["x1", "x2", "x3", "allna", "cst", "one", "bin", "nint", "pos"])
        # Target subset excluding col 4 (allna) and col 9? Include col 9 to test pos, exclude col 4 check
        meta_da = MacroEconometricModels._mi_col_metadata(cs_da, X_da)
        meta_da.tcode[9] = 4
        mu0, S0, _, _ = MacroEconometricModels._mi_em_mvn_fit(X_da; max_iter=30, tol=1e-5)
        targets_da = [1, 2, 3, 5, 6, 7, 8, 9]
        draws_da = [
            MacroEconometricModels._mi_da_mvn_one(
                rng, X_da, mu0, S0, targets_da, meta_da; max_cycles=5, preserve_domain=true
            ) for _ in 1:4
        ]
        for dm in draws_da
            obs_mask = .!isnan.(X_da)
            @test dm[obs_mask] == X_da[obs_mask]
            @test all(isnan, dm[:, 4])          # all-NaN col untouched
            @test all(==(5.0), dm[:, 5])        # constant col pinned at 5.0
            @test all(==(4.0), dm[:, 6])        # single-obs col pinned at 4.0
            @test all(v -> v == 0.0 || v == 1.0, dm[:, 7])
            @test all(isinteger, dm[:, 8])
            @test all(>(0.0), dm[:, 9])
        end
        @test std([dm[2, 1] for dm in draws_da]) > 0.0
        @test std([dm[4, 9] for dm in draws_da]) > 0.0

        # Non-target column strictly untouched under :em_mvn with vars subset
        mi_sub = impute_multiple(cs_da; M=3, method=:em_mvn, vars=[1, 5, 6], max_cycles=3, seed=22)
        for m in 1:3
            @test all(isnan, mi_sub[m].data[:, 4])
            @test isnan(mi_sub[m].data[4, 9])
            @test all(==(5.0), mi_sub[m].data[:, 5])
            @test all(==(4.0), mi_sub[m].data[:, 6])
        end

        # _mi_da_mvn_one with zero active columns (all constant or all-NaN)
        X_cst = [5.0 NaN; 5.0 NaN; NaN NaN]
        cs_cst = CrossSectionData(X_cst; varnames=["c1", "c2"])
        mi_cst = impute_multiple(cs_cst; M=3, method=:em_mvn, max_cycles=2, seed=23)
        @test all(m -> all(==(5.0), m.data[:, 1]) && all(isnan, m.data[:, 2]), mi_cst)

        # MICE corners: empty visit_order, single-col PMM, all-const predictors, const binary,
        # n_obs <= 2, negative-integer domain, and non-target vars preserved
        X_m1 = [1.0 NaN; 1.0 NaN; 1.0 NaN; 1.0 NaN]
        mi_empty_v = impute_multiple(CrossSectionData(X_m1; varnames=["c", "na"]); M=3, method=:mice, vars=[:na], seed=24)
        @test all(m -> all(==(0.0), m.data[:, 2]) && m.data[:, 1] == ones(4), mi_empty_v)

        X_m2 = [
            5.0  0.0  -3.0  1.0;
            5.0  0.0  -1.0  2.0;
            5.0  NaN   0.0  NaN;
            5.0  0.0   2.0  4.0;
            5.0  0.0   4.0  NaN;
            5.0  NaN  NaN   6.0;
        ]
        # col 1 const => isempty(active); col 2 all-zero binary; col 3 neg int; col 4 target
        cs_m2 = CrossSectionData(X_m2; varnames=["cst", "bin0", "nint", "y"])
        mi_pmm1 = impute_multiple(cs_m2; M=4, method=:pmm, vars=[:y], max_cycles=3, seed=25)
        @test all(m -> isnan(m.data[3, 2]) && isnan(m.data[6, 3]), mi_pmm1)
        @test all(m -> m.data[[1, 2, 4], 4] == [1.0, 2.0, 4.0], mi_pmm1)
        @test std([mi_pmm1[m].data[3, 4] for m in 1:4]) > 0.0

        mi_bin0 = impute_multiple(cs_m2; M=3, method=:mice, vars=[:bin0, :nint], max_cycles=2, seed=26)
        @test all(m -> all(==(0.0), m.data[:, 2]) && isinteger(m.data[6, 3]), mi_bin0)

        # Tiny n_obs <= 2 branch and isempty(active) branch inside _mi_mice_one
        X_tiny = [1.0 10.0; 2.0 20.0; 3.0 NaN; 4.0 NaN]
        mi_tiny = impute_multiple(CrossSectionData(X_tiny; varnames=["x", "y"]); M=4, method=:mice, max_cycles=2, seed=27)
        @test all(m -> all(v -> v in (10.0, 20.0), m.data[3:4, 2]), mi_tiny)
        X_cp = [5.0 1.0; 5.0 2.0; 5.0 NaN; 5.0 4.0; 5.0 NaN]
        mi_cp = impute_multiple(CrossSectionData(X_cp; varnames=["c", "y"]); M=4, method=:mice, vars=[:y], max_cycles=2, seed=28)
        @test all(m -> all(v -> v in (1.0, 2.0, 4.0), m.data[[3, 5], 2]) && m.data[:, 1] == fill(5.0, 5), mi_cp)
    end

    # =========================================================================
    # 3. Panel :mc_nnm_boot, Soft-Impute Corners & Panel Container Metadata
    # =========================================================================
    @testset "Panel soft-impute, CV lambda, ABB fallback and container metadata" begin
        rng = Xoshiro(2203)

        # _mi_soft_impute_2way edge paths: zero weight, zero row/col, rank_eff == 0
        Y0 = [1.0 2.0; 3.0 4.0]
        a0, g0, L0, r0, c0 = MacroEconometricModels._mi_soft_impute_2way(Y0, zeros(2, 2), 1.0)
        @test c0 && r0 == 0 && a0 == zeros(2) && g0 == zeros(2) && L0 == zeros(2, 2)
        W_sp = [1.0 0.0; 0.0 0.0]
        a1, g1, L1, r1, _ = MacroEconometricModels._mi_soft_impute_2way(Y0, W_sp, 100.0; max_iter=20)
        @test r1 == 0 && L1 == zeros(2, 2) && a1[2] == 0.0 && g1[2] == 0.0

        # _mi_select_lambda_cv: constant matrix (smax <= 1e-12) and n_obs < 10
        @test MacroEconometricModels._mi_select_lambda_cv(rng, fill(3.0, 4, 4), trues(4, 4)) == 0.0
        lam_s = MacroEconometricModels._mi_select_lambda_cv(
            rng, [1.0 2.0 3.0; 4.0 5.0 6.0; 7.0 8.0 9.0],
            BitMatrix([true true false; true true true; false true true]),
        )
        @test lam_s > 0.0

        # Single-group panel (G < 2) triggers ABB fallback in _mi_mc_nnm_boot
        df_1g = DataFrame(id=ones(Int, 5), t=1:5, y=[1.0, 2.0, NaN, 4.0, 5.0],
                          b=[0.0, 1.0, NaN, 1.0, 0.0], full=[1.0, 2.0, 3.0, 4.0, 5.0],
                          allna=fill(NaN, 5))
        pd_1g = xtset(df_1g, :id, :t; frequency=Yearly)
        mi_1g = impute_multiple(pd_1g; M=4, method=:mc_nnm_boot, seed=31)
        @test all(m -> m.data[[1, 2, 4, 5], 1] == [1.0, 2.0, 4.0, 5.0], mi_1g)
        @test all(m -> m.data[3, 1] in (1.0, 2.0, 4.0, 5.0), mi_1g)
        @test all(m -> all(isnan, m.data[:, 4]), mi_1g)

        # Exact noiseless additive panel => resid_pools empty (ne == 0) + explicit lambda + domain + cohort/time_labels
        G, Tp = 5, 5
        gid = repeat(1:G; inner=Tp)
        tid = repeat(1:Tp; outer=G)
        y_add = Float64[gid[i] + 2.0 * tid[i] for i in 1:(G * Tp)]
        y_add[[3, 12, 22]] .= NaN
        bin_p = Float64[(gid[i] + tid[i]) % 2 == 0 ? 1.0 : 0.0 for i in 1:(G * Tp)]
        bin_p[[4, 18]] .= NaN
        coh_p = [g <= 2 ? 3 : 0 for g in gid]
        tl_p = ["Y$(2000 + t)" for t in tid]
        pd_meta = PanelData{Float64}(
            hcat(y_add, bin_p), ["y", "b"], Yearly, [1, 1],
            gid, tid, coh_p, ["g$g" for g in 1:G], G, 2, G * Tp, true,
            "meta panel", Dict{String,String}(), Symbol[], tl_p,
        )
        mi_lam = impute_multiple(pd_meta; M=4, method=:dfm, lambda=0.0, seed=32)
        @test mi_lam.method == :dfm
        @test mi_lam[1].cohort_id == coh_p
        @test mi_lam[1].time_labels == tl_p
        # At lambda=0.0, _mi_soft_impute_2way leaves L unshrunk (zero observed residuals, empty resid_pools),
        # so missing cells stay at the 1-step masked row+column additive projection across all draws;
        # preserve_domain=true additionally rounds non-negative integer column y_add to integers.
        mi_lam_raw = impute_multiple(pd_meta; M=4, method=:dfm, lambda=0.0, preserve_domain=false, seed=32)
        a_1step = [mean(y_add[i] for i in 1:length(y_add) if gid[i] == g && !isnan(y_add[i])) for g in 1:G]
        g_1step = [mean(y_add[i] - a_1step[gid[i]] for i in 1:length(y_add) if tid[i] == t && !isnan(y_add[i])) for t in 1:Tp]
        for idx in (3, 12, 22)
            pred_1step = a_1step[gid[idx]] + g_1step[tid[idx]]
            @test all(m -> isapprox(mi_lam_raw[m].data[idx, 1], pred_1step; atol=1e-10), 1:4)
            @test all(m -> mi_lam[m].data[idx, 1] == round(pred_1step), 1:4)
            @test std([mi_lam_raw[m].data[idx, 1] for m in 1:4]) < 1e-12
        end
        # Strictly positive nuclear-norm penalty shrinks L=0 and recovers exact two-way FE truth.
        mi_lam1 = impute_multiple(pd_meta; M=4, method=:dfm, lambda=1.0, seed=32)
        for idx in (3, 12, 22)
            truth = gid[idx] + 2.0 * tid[idx]
            @test all(m -> abs(mi_lam1[m].data[idx, 1] - truth) < 1e-5, 1:4)
        end
        @test all(m -> all(v -> v == 0.0 || v == 1.0, m.data[:, 2]), mi_lam)
    end

    # =========================================================================
    # 4. _mi_fit_arima_ssm & _mi_ssm_impute_col (d = 0, 1, 2; fallback; BSM)
    # =========================================================================
    @testset "ARIMA SSM orders (d=0,1,2), Yule-Walker fallback and BSM/sparse corners" begin
        rng = Xoshiro(2204)
        @test_throws ArgumentError MacroEconometricModels._mi_fit_arima_ssm(collect(1.0:15.0), -1, 0, 0)
        @test_throws ArgumentError MacroEconometricModels._mi_fit_arima_ssm(collect(1.0:15.0), 1, 3, 0)
        @test MacroEconometricModels._mi_linear_fill_vec(fill(NaN, 5)) == zeros(5)

        # _mi_extract_obs_draws shape check
        @test_throws ArgumentError MacroEconometricModels._mi_extract_obs_draws(
            (obs=zeros(3, 1, 2),), 4, 1, 2
        )

        # Stationary ARMA(1,1) (d=0, q=1 => init_mode=:stationary)
        T_a = 40
        e0 = randn(rng, T_a + 1)
        y_d0 = zeros(T_a)
        for t in 2:T_a
            y_d0[t] = 5.0 + 0.5 * (y_d0[t - 1] - 5.0) + e0[t] + 0.25 * e0[t - 1]
        end
        y_d0[1] = 5.0 + e0[1]
        y_d0[[10, 11, 25]] .= NaN
        ts_d0 = TimeSeriesData(y_d0; varname="d0", frequency=Other)
        mi_d0_t = impute_multiple(ts_d0; M=4, method=:kalman_arima, p_ar=1, d_ar=0, q_ar=1, seed=41, threaded=true)
        mi_d0_s = impute_multiple(ts_d0; M=4, method=:kalman_arima, p_ar=1, d_ar=0, q_ar=1, seed=41, threaded=false)
        for m in 1:4
            @test isequal(mi_d0_t[m].data, mi_d0_s[m].data)
            @test mi_d0_t[m].data[.!isnan.(ts_d0.data)] == ts_d0.data[.!isnan.(ts_d0.data)]
        end
        @test mean(std(hcat((mi_d0_t[m].data[[10, 11, 25], 1] for m in 1:4)...); dims=2)) > 0.05

        # Integrated ARIMA(1,1,1) (d=1, q=1 => r >= 2 branch)
        y_d1 = cumsum(0.1 .+ 0.3 .* randn(rng, T_a))
        y_d1[[12, 24]] .= NaN
        mi_d1 = impute_multiple(TimeSeriesData(y_d1; varname="d1"); M=4, method=:kalman_arima, p_ar=1, d_ar=1, q_ar=1, seed=42)
        @test all(m -> mi_d1[m].data[.!isnan.(y_d1), 1] == y_d1[.!isnan.(y_d1)], 1:4)
        @test mean(std(hcat((mi_d1[m].data[[12, 24], 1] for m in 1:4)...); dims=2)) > 0.01

        # Twice-integrated ARIMA(1,2,1) (d=2, q=1 => r >= 2 branch)
        y_d2 = cumsum(cumsum(0.05 .+ 0.15 .* randn(rng, T_a)))
        y_d2[[14, 26]] .= NaN
        mi_d2 = impute_multiple(TimeSeriesData(y_d2; varname="d2"); M=4, method=:kalman_arima, p_ar=1, d_ar=2, q_ar=1, seed=43)
        @test all(m -> mi_d2[m].data[.!isnan.(y_d2), 1] == y_d2[.!isnan.(y_d2)], 1:4)
        @test mean(std(hcat((mi_d2[m].data[[14, 26], 1] for m in 1:4)...); dims=2)) > 0.01

        # Short series (n = 8 < 10) triggers estimate_arima catch -> Yule-Walker fallback for d=0 and d=1
        y_yw = [1.0, 2.5, NaN, 4.0, 3.2, 5.1, 4.8, 6.0]
        mi_yw0 = impute_multiple(TimeSeriesData(y_yw; varname="yw"); M=3, method=:kalman_arima, p_ar=1, d_ar=0, q_ar=0, seed=44)
        mi_yw1 = impute_multiple(TimeSeriesData(y_yw; varname="yw"); M=3, method=:kalman_arima, p_ar=1, d_ar=1, q_ar=0, seed=45)
        @test std([mi_yw0[m].data[3, 1] for m in 1:3]) > 0.0
        @test std([mi_yw1[m].data[3, 1] for m in 1:3]) > 0.0
        @test all(m -> mi_yw0[m].data[[1, 2, 4, 5, 6, 7, 8], 1] == y_yw[[1, 2, 4, 5, 6, 7, 8]], 1:3)

        # _mi_ssm_impute_col: full col, 0-obs & 1-obs ABB fallback, BSM short fallback, trig seasonal
        draws_full, conv_f = MacroEconometricModels._mi_ssm_impute_col([1.0, 2.0, 3.0], :kalman_trend, Other, 3, 10)
        @test conv_f && all(v -> v == [1.0, 2.0, 3.0], draws_full)
        draws_0, conv_0 = MacroEconometricModels._mi_ssm_impute_col([NaN, NaN, NaN], :kalman_trend, Other, 3, 11)
        @test conv_0 && all(v -> v == zeros(3), draws_0)
        draws_1, conv_1 = MacroEconometricModels._mi_ssm_impute_col([NaN, 7.5, NaN], :kalman_trend, Other, 3, 12)
        @test conv_1 && all(v -> v == fill(7.5, 3), draws_1)
        y_bsm_s = [1.0, 2.6, NaN, 2.9, 5.2]
        mi_bsm_s = impute_multiple(TimeSeriesData(y_bsm_s; varname="bs", frequency=Quarterly); M=3, method=:kalman_bsm, s=4, seed=46)
        @test std([mi_bsm_s[m].data[3, 1] for m in 1:3]) > 0.0
        y_bsm_tr = [10.0 + 0.1 * t + 2.0 * sin(2pi * t / 4.0) + 0.1 * randn(rng) for t in 1:24]
        y_bsm_tr[[8, 16]] .= NaN
        mi_bsm_tr = impute_multiple(
            TimeSeriesData(y_bsm_tr; varname="bt", frequency=Quarterly);
            M=3, method=:kalman_bsm, s=4, seasonal=:trigonometric, seed=47,
        )
        @test all(m -> mi_bsm_tr[m].data[.!isnan.(y_bsm_tr), 1] == y_bsm_tr[.!isnan.(y_bsm_tr)], 1:3)
        @test mean(std(hcat((mi_bsm_tr[m].data[[8, 16], 1] for m in 1:3)...); dims=2)) > 0.0
    end

    # =========================================================================
    # 5. Exact tcode (1..7) Forward/Inverse, D2-LS Anchor & Nonpos Demotion
    # =========================================================================
    @testset "tcode (1..7) forward transform, D2-LS and exact reconstruction identities" begin
        t_g = Float64.(1:18)
        z_true = [10.0 + 0.5 * t + 0.08 * t^2 + 0.3 * sin(0.5 * t) for t in t_g]
        mask_pos = [1, 2, 6, 7, 17, 18] # leading + interior + trailing NaN runs
        z_miss = copy(z_true)
        z_miss[mask_pos] .= NaN
        obs_m = .!isnan.(z_miss)

        # Forward transform across all 7 codes + non-positive demotions + invalid code + sparse series
        X_fwd = hcat(
            z_true,
            z_true,
            z_true,
            z_true,
            z_true,
            z_true,
            z_true,
            [-1.0; z_true[2:end]],  # tc=4 -> 1
            [-1.0; z_true[2:end]],  # tc=5 -> 2
            [-1.0; z_true[2:end]],  # tc=6 -> 3
            [-1.0; z_true[2:end]],  # tc=7 -> 1
            z_true,                 # tc=99 -> 1
            [1.0; NaN; NaN; 4.0; fill(NaN, 14)], # sparse tc=2 -> 1
        )
        tc_in = [1, 2, 3, 4, 5, 6, 7, 4, 5, 6, 7, 99, 2]
        Y_tr, eff_tc = MacroEconometricModels._mi_dfm_tcode_forward(X_fwd, tc_in, 1)
        @test eff_tc == [1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 1, 1, 1]
        @test Y_tr[:, 1] == z_true
        @test Y_tr[2:end, 2] ≈ diff(z_true) atol = 1e-12
        @test Y_tr[3:end, 3] ≈ diff(diff(z_true)) atol = 1e-12
        @test Y_tr[:, 4] ≈ log.(z_true) atol = 1e-12
        @test Y_tr[2:end, 5] ≈ diff(log.(z_true)) atol = 1e-12
        @test Y_tr[3:end, 6] ≈ diff(diff(log.(z_true))) atol = 1e-12
        r_true = [NaN; z_true[2:end] ./ z_true[1:end-1] .- 1.0]
        dr_true = [NaN; NaN; r_true[3:end] .- r_true[2:end-1]]
        @test Y_tr[3:end, 7] ≈ dr_true[3:end] atol = 1e-12

        # Exact round-trip reconstruction on all 7 tcodes (interior + leading + trailing)
        sim_map = Dict(
            1 => z_true,
            2 => [NaN; diff(z_true)],
            3 => [NaN; NaN; diff(diff(z_true))],
            4 => log.(z_true),
            5 => [NaN; diff(log.(z_true))],
            6 => [NaN; NaN; diff(diff(log.(z_true)))],
            7 => dr_true,
        )
        for tc in 1:7
            out = copy(z_miss)
            MacroEconometricModels._mi_reconstruct_col_tcode!(out, z_miss, sim_map[tc], tc)
            @test out[obs_m] == z_true[obs_m] # exact observed-anchor pinning
            tol = tc in (3, 6) ? 1e-5 : 1e-9
            @test out ≈ z_true atol = tol
            tc in (4, 5, 6, 7) && @test all(>(0.0), out)
        end

        # _mi_reconstruct_d1_bridge! all-missing and non-finite dz fallback
        z_allna = fill(NaN, 4)
        @test all(isnan, MacroEconometricModels._mi_reconstruct_d1_bridge!(z_allna, zeros(4), fill(false, 4)))
        z_lin1 = [10.0, NaN, NaN, 16.0]
        MacroEconometricModels._mi_reconstruct_d1_bridge!(z_lin1, fill(NaN, 4), [true, false, false, true])
        @test z_lin1 ≈ [10.0, 12.0, 14.0, 16.0] atol = 1e-12

        # _mi_reconstruct_d2_ls! edge cases: no missing, n_obs < 2, eq == 0
        z_nomiss = [1.0, 2.0, 4.0]
        @test MacroEconometricModels._mi_reconstruct_d2_ls!(copy(z_nomiss), [NaN, NaN, 1.0], fill(true, 3)) == z_nomiss
        z_1obs = [NaN, 5.0, NaN, NaN]
        MacroEconometricModels._mi_reconstruct_d2_ls!(z_1obs, [NaN, NaN, 0.0, 0.0], [false, true, false, false])
        @test z_1obs == fill(5.0, 4)
        z_eq0 = [10.0, NaN, NaN, 16.0]
        MacroEconometricModels._mi_reconstruct_d2_ls!(z_eq0, fill(NaN, 4), [true, false, false, true])
        @test z_eq0 ≈ [10.0, 12.0, 14.0, 16.0] atol = 1e-12

        # _mi_reconstruct_col_tcode! no-obs, all-obs, and tc=7 fallbacks (1+r<=0 & !any(r_mask))
        out_na = fill(NaN, 4)
        MacroEconometricModels._mi_reconstruct_col_tcode!(out_na, fill(NaN, 4), zeros(4), 1)
        @test all(isnan, out_na)
        out_fo = [1.0, 2.0, 3.0]
        MacroEconometricModels._mi_reconstruct_col_tcode!(out_fo, [1.0, 2.0, 3.0], zeros(3), 2)
        @test out_fo == [1.0, 2.0, 3.0]

        orig_t7a = [100.0, 102.0, NaN, NaN, 108.0, 110.0]
        out_t7a = copy(orig_t7a)
        MacroEconometricModels._mi_reconstruct_col_tcode!(out_t7a, orig_t7a, [0.0, 0.0, -5.0, 5.0, 0.0, 0.0], 7)
        @test out_t7a ≈ MacroEconometricModels._mi_linear_fill_vec(orig_t7a) atol = 1e-12
        orig_t7b = [100.0, NaN, 104.0, NaN, 108.0]
        out_t7b = copy(orig_t7b)
        MacroEconometricModels._mi_reconstruct_col_tcode!(out_t7b, orig_t7b, zeros(5), 7)
        @test out_t7b ≈ MacroEconometricModels._mi_linear_fill_vec(orig_t7b) atol = 1e-12
    end

    # =========================================================================
    # 6. _mi_dfm_impute_ts Corners, Mixed tcodes (1..7) & _mi_ssm_impute_panel
    # =========================================================================
    @testset "DFM mixed-tcode/degenerate corners and unbalanced panel SSM MI" begin
        rng = Xoshiro(2205)

        # Na == 0 (all constant)
        ts_c0 = TimeSeriesData([2.0 5.0; 2.0 5.0; NaN 5.0; 2.0 NaN]; varnames=["c1", "c2"])
        mi_c0 = impute_multiple(ts_c0; M=3, method=:dfm, seed=51)
        @test all(m -> all(==(2.0), m.data[:, 1]) && all(==(5.0), m.data[:, 2]), mi_c0)

        # Na == 1 (1 active + 1 constant, with domain preservation)
        y_act = Float64[10.0 + 0.5 * t + 0.3 * randn(rng) for t in 1:16]
        y_act[[5, 11]] .= NaN
        ts_c1 = TimeSeriesData(hcat(y_act, fill(3.0, 16)); varnames=["a", "c"], tcode=[4, 1])
        mi_c1 = impute_multiple(ts_c1; M=4, method=:dfm, seed=52)
        @test all(m -> all(>(0.0), m.data[:, 1]) && all(==(3.0), m.data[:, 2]), mi_c1)
        @test std([mi_c1[m].data[5, 1] for m in 1:4]) > 0.0

        # const_tr (exact linear tcode=2 series becomes constant Δy=1) + Nf == 1 fallback
        y_lin = collect(1.0:16.0)
        y_lin[[6, 16]] .= NaN
        ts_nf1 = TimeSeriesData(hcat(y_lin, y_act); varnames=["lin", "act"], tcode=[2, 1])
        mi_nf1 = impute_multiple(ts_nf1; M=3, method=:dfm, seed=53)
        @test all(m -> m.data[6, 1] ≈ 6.0 && m.data[16, 1] ≈ 16.0, mi_nf1)
        @test std([mi_nf1[m].data[5, 2] for m in 1:3]) > 0.0

        # Nf >= 2 && T_obs <= p_eff + 1 short-TS fallback
        ts_sp = TimeSeriesData([1.0 2.0; NaN 4.0; 3.5 3.0; 1.8 5.0]; varnames=["a", "b"])
        mi_sp = impute_multiple(ts_sp; M=3, method=:dfm, p=3, seed=54)
        @test std([mi_sp[m].data[2, 1] for m in 1:3]) > 0.0

        # Full multivariate DFM across ALL 7 tcodes (1..7) with interior & trailing ragged edges
        T_d = 36
        t_d = Float64.(1:T_d)
        f_d = cumsum(0.2 .* randn(rng, T_d))
        s_pos = 100.0 .* exp.(0.008 .* t_d .+ 0.012 .* sin.(0.45 .* t_d) .+ 0.006 .* f_d)
        Y_all = hcat(
            f_d .+ 0.1 .* randn(rng, T_d),
            cumsum(0.1 .+ 0.2 .* f_d .+ 0.1 .* randn(rng, T_d)),
            cumsum(cumsum(0.01 .+ 0.01 .* randn(rng, T_d))),
            s_pos,
            s_pos .* exp.(0.004 .* randn(rng, T_d)),
            s_pos .* exp.(0.003 .* randn(rng, T_d)),
            s_pos .* exp.(0.002 .* randn(rng, T_d)),
        )
        Y_all[15:16, 1] .= NaN; Y_all[T_d, 1] = NaN
        Y_all[12:13, 2] .= NaN; Y_all[T_d, 2] = NaN
        Y_all[18:19, 3] .= NaN
        Y_all[10:11, 4] .= NaN; Y_all[T_d, 4] = NaN
        Y_all[20:21, 5] .= NaN; Y_all[T_d, 5] = NaN
        Y_all[14:15, 6] .= NaN
        Y_all[16:17, 7] .= NaN; Y_all[T_d, 7] = NaN
        ts_all = TimeSeriesData(Y_all; varnames=["t$k" for k in 1:7],
                                frequency=Quarterly, tcode=[1, 2, 3, 4, 5, 6, 7])
        mi_all = impute_multiple(ts_all; M=4, method=:dfm, r=2, p=1, tcode_transform=true, seed=55)
        obs_all = .!isnan.(Y_all)
        for m in 1:4
            @test mi_all[m].data[obs_all] == Y_all[obs_all]
            @test all(isfinite, mi_all[m].data)
            @test all(>(0.0), mi_all[m].data[:, 4:7])
        end
        @test std([mi_all[m].data[15, 1] for m in 1:4]) > 0.0
        @test std([mi_all[m].data[16, 7] for m in 1:4]) > 0.0

        # End-to-end Rubin variance-decomposition & Barnard-Rubin dof <= nu_obs check
        p_dfm = pool_mi(mi_all) do d
            estimate_reg(d[:, :t1], hcat(ones(nobs(d)), d[:, :t2]))
        end
        @test p_dfm.vcov_total ≈ p_dfm.vcov_within .+ (1.0 + 1.0 / p_dfm.m) .* p_dfm.vcov_between atol = 1e-12
        @test p_dfm.vcov_between[1, 1] > 0.0
        for j in 1:2
            lam_j = (1.0 + 1.0 / p_dfm.m) * p_dfm.vcov_between[j, j] / p_dfm.vcov_total[j, j]
            nu_obs_j = ((p_dfm.dof_complete + 1.0) / (p_dfm.dof_complete + 3.0)) * p_dfm.dof_complete * (1.0 - lam_j)
            @test p_dfm.dof_mi[j] <= nu_obs_j + 1e-12
        end

        # Unbalanced PanelData SSM imputation (:kalman_trend, :kalman_bsm, :kalman_arima)
        # Entity 1: complete; Entity 2: interior & edge NaNs; Entity 3: short sparse (1 obs);
        # Entity 4: binary domain column + non-target col
        gid_p = vcat(fill(1, 12), fill(2, 12), fill(3, 3), fill(4, 8))
        tid_p = vcat(1:12, 1:12, 1:3, 1:8)
        y_p = Float64[
            g == 1 ? (2.0 + 0.3 * t + 0.1 * sin(t)) :
            g == 2 ? (5.0 + 0.2 * t + 0.2 * randn(rng)) :
            g == 3 ? 10.0 :
            (3.0 + 0.4 * t + 0.15 * randn(rng))
            for (g, t) in zip(gid_p, tid_p)
        ]
        y_p[[13, 17, 18, 24]] .= NaN   # entity 2 leading, interior, trailing
        y_p[[25, 27]] .= NaN           # entity 3 only 1 obs (row 26)
        y_p[30] = NaN                  # entity 4
        b_p = Float64[(i % 2 == 0) ? 1.0 : 0.0 for i in eachindex(gid_p)]
        b_p[[15, 31]] .= NaN
        pd_ssm = PanelData{Float64}(
            hcat(y_p, b_p), ["y", "b"], Quarterly, [1, 1],
            gid_p, tid_p, nothing, ["e1", "e2", "e3", "e4"], 4, 2, length(gid_p), false,
            "ssm panel", Dict{String,String}(), Symbol[], nothing,
        )
        for meth in (:kalman_trend, :kalman_bsm, :kalman_arima)
            kw = meth === :kalman_arima ? (p_ar=1, d_ar=0, q_ar=0) : NamedTuple()
            mi_ps = impute_multiple(pd_ssm; M=3, method=meth, seed=60, kw...)
            @test mi_ps.method == meth
            obs_ps = .!isnan.(pd_ssm.data)
            for m in 1:3
                @test mi_ps[m].data[obs_ps] == pd_ssm.data[obs_ps]
                @test all(v -> v == 0.0 || v == 1.0, mi_ps[m].data[:, 2])
                @test mi_ps[m].data[25, 1] == 10.0 && mi_ps[m].data[27, 1] == 10.0
            end
            @test std([mi_ps[m].data[17, 1] for m in 1:3]) > 0.0
        end
        # 1T == NT check on panel SSM
        mi_pt = impute_multiple(pd_ssm; M=4, method=:kalman_trend, seed=61, threaded=true)
        mi_ps1 = impute_multiple(pd_ssm; M=4, method=:kalman_trend, seed=61, threaded=false)
        @test all(m -> isequal(mi_pt[m].data, mi_ps1[m].data), 1:4)
        # Strict vars subset leaves col 2 NaN untouched
        mi_pvar = impute_multiple(pd_ssm; M=3, method=:kalman_trend, vars=[:y], seed=62)
        @test all(m -> isnan(m.data[15, 2]) && isnan(m.data[31, 2]), mi_pvar)
    end

    # =========================================================================
    # 7. _mi_filter_gap_mask! (TS all-NaN & Unbalanced Unsorted PanelData)
    # =========================================================================
    @testset "Gap masking: fill_edges=false and max_gap on TS and PanelData" begin
        # TimeSeriesData with all-NaN column & fill_edges=false => zero eligible cells
        ts_na = TimeSeriesData(fill(NaN, 8, 1); varnames=["x"], frequency=Quarterly)
        mi_na = impute_multiple(ts_na; M=3, method=:kalman_trend, fill_edges=false, seed=70)
        @test !any(mi_na.imputed_mask)
        @test all(m -> all(isnan, m.data), mi_na)

        # PanelData with unsorted rows, all-NaN entity, leading/trailing runs, gap<=max_gap & gap>max_gap
        gid_g = vcat(fill(1, 10), fill(2, 4))
        tid_g = vcat([10, 9, 8, 7, 6, 5, 4, 3, 2, 1], [4, 2, 3, 1]) # deliberately unsorted
        # For entity 1 sorted t=1..10: [NaN, 2.0, NaN, 4.0, NaN, NaN, NaN, 8.0, 9.0, NaN]
        # Leading t=1 (edge), t=3 (gap=1 <= max_gap=2), t=5..7 (gap=3 > 2), trailing t=10 (edge)
        vals_by_t = Dict(1=>NaN, 2=>2.0, 3=>NaN, 4=>4.0, 5=>NaN, 6=>NaN, 7=>NaN, 8=>8.0, 9=>9.0, 10=>NaN)
        y_g = vcat([vals_by_t[t] for t in tid_g[1:10]], fill(NaN, 4))
        pd_g = PanelData{Float64}(
            reshape(y_g, :, 1), ["y"], Yearly, [1],
            gid_g, tid_g, nothing, ["e1", "e2"], 2, 1, length(gid_g), false,
            "gap panel", Dict{String,String}(), Symbol[], nothing,
        )
        mi_gap = impute_multiple(pd_g; M=3, method=:kalman_trend, fill_edges=false, max_gap=2, seed=71)
        # Map sorted t for entity 1 back to row positions
        r_of_t = Dict(tid_g[i] => i for i in 1:10)
        @test !mi_gap.imputed_mask[r_of_t[1], 1] && isnan(mi_gap[1].data[r_of_t[1], 1])
        @test !mi_gap.imputed_mask[r_of_t[10], 1] && isnan(mi_gap[1].data[r_of_t[10], 1])
        @test mi_gap.imputed_mask[r_of_t[3], 1] && all(m -> isfinite(m.data[r_of_t[3], 1]), mi_gap)
        for t in (5, 6, 7)
            @test !mi_gap.imputed_mask[r_of_t[t], 1] && isnan(mi_gap[1].data[r_of_t[t], 1])
        end
        @test all(i -> !mi_gap.imputed_mask[i, 1] && isnan(mi_gap[1].data[i, 1]), 11:14)

        # Validation guards for max_gap and lambda
        @test_throws ArgumentError impute_multiple(ts_na; M=3, max_gap=0)
        @test_throws ArgumentError impute_multiple(ts_na; M=3, lambda=-0.5)
        @test_throws ArgumentError impute_multiple(ts_na; M=3, lambda=NaN)
    end

    # =========================================================================
    # 8. pool_mi, test_wald_mi, Tables, Collection & Show/Report Corner Paths
    # =========================================================================
    @testset "Pooling/Wald edge cases, minimal-model fallbacks and display paths" begin
        # Minimal model lacking dof_residual, coefnames, nobs, islinear
        mm1 = _MIMinModel([1.0, 2.0], [0.2 0.0; 0.0 0.3])
        mm2 = _MIMinModel([1.4, 1.8], [0.2 0.0; 0.0 0.3])
        p_min = pool_mi([mm1, mm2]; conf_level=0.90)
        @test isinf(p_min.dof_complete)
        @test p_min.coefnames == ["x1", "x2"]
        @test p_min.nobs == 0
        @test !p_min.is_linear

        # Validation errors in pool_mi
        @test_throws ArgumentError pool_mi([_MIMinModel(Float64[], zeros(0, 0)), _MIMinModel(Float64[], zeros(0, 0))])
        @test_throws ArgumentError pool_mi([_MIMinModel([1.0, 2.0], zeros(1, 1)), mm1])
        @test_throws DataValidationError pool_mi([_MIMinModel([NaN, 1.0], [0.1 0.0; 0.0 0.1]), mm1])
        @test_throws ArgumentError pool_mi([mm1, _MIMinModel([1.0, 2.0], zeros(1, 1))])
        @test_throws DataValidationError pool_mi([mm1, _MIMinModel([1.0, Inf], [0.1 0.0; 0.0 0.1])])
        @test_throws ArgumentError pool_mi([mm1, mm2]; dof_complete=0.0)
        @test_throws ArgumentError pool_mi([mm1, mm2]; dof_complete=NaN)

        # W_jj == 0, B_jj > 0 (finite & infinite dof_complete) => riv=Inf, fmi=1.0, dof_mi=min(M-1, nu_com)
        z_m1 = _MIOraCornerModel([1.0, 2.0], zeros(2, 2), 10.0, 20, ["a", "b"], true)
        z_m2 = _MIOraCornerModel([2.0, 2.0], zeros(2, 2), 10.0, 20, ["a", "b"], true)
        z_m3 = _MIOraCornerModel([3.0, 2.0], zeros(2, 2), 10.0, 20, ["a", "b"], true)
        p_zw = pool_mi([z_m1, z_m2, z_m3]; conf_level=0.90)
        @test isinf(p_zw.riv[1]) && p_zw.fmi[1] == 1.0 && p_zw.dof_mi[1] == 2.0
        @test p_zw.riv[2] == 0.0
        @test p_zw.fmi[2] == 0.0
        @test isnan(p_zw.t_stats[2])
        @test isnan(p_zw.pvalues[2])
        p_zw_inf = pool_mi([z_m1, z_m2, z_m3]; conf_level=0.95, dof_complete=Inf)
        @test p_zw_inf.dof_mi[1] == 2.0 && isinf(p_zw_inf.dof_mi[2]) && p_zw_inf.fmi[2] == 0.0
        ci_inf = StatsAPI.confint(p_zw_inf; level=0.95)
        @test ci_inf[2, 1] == 2.0 && ci_inf[2, 2] == 2.0 # Normal() branch with se == 0

        # Tables.rows / Tables.schema
        @test Tables.schema(p_zw_inf).names == (:term, :estimate, :std_error, :stat, :p_value,
                                                :ci_lower, :ci_upper, :dof_mi, :riv, :fmi)
        @test length(collect(Tables.rows(p_zw_inf))) == 2

        # test_wald_mi errors + nu_w == Inf Chisq branch + t_km <= 4 with finite nu_com
        @test_throws ArgumentError test_wald_mi(p_min, zeros(0, 2))
        @test_throws ArgumentError test_wald_mi(p_min, [1.0 0.0], [0.0, 0.0])
        @test_throws ArgumentError test_wald_mi(p_min, [NaN 0.0], [0.0])
        @test_throws ArgumentError test_wald_mi(p_min, [1.0 0.0], [Inf])
        @test_throws ArgumentError test_wald_mi(p_min, Int[])

        id_inf = _MIOraCornerModel([1.2, -0.4], [0.1 0.0; 0.0 0.2], Inf, 20, ["a", "b"], true)
        p_id_inf = pool_mi([id_inf, id_inf]; conf_level=0.90)
        w_inf = test_wald_mi(p_id_inf, [1, 2])
        @test isinf(w_inf.df2)
        @test w_inf.pvalue ≈ ccdf(Chisq(2), 2 * w_inf.statistic) atol = 1e-12

        # t_km = 2*(3-1) = 4 <= 4 with finite nu_com = 15.0
        f_m = [_MIOraCornerModel([1.0 + 0.3 * m, -0.2 * m], [0.1 0.0; 0.0 0.2], 15.0, 20, ["a", "b"], true) for m in 1:3]
        p_t4 = pool_mi(f_m; conf_level=0.90)
        w_t4 = test_wald_mi(p_t4, [1, 2])
        nu_lrr4 = 0.5 * 4.0 * 1.5 * (1.0 + 1.0 / w_t4.riv_bar)^2
        lam_b4 = w_t4.riv_bar / (1.0 + w_t4.riv_bar)
        nu_obs4 = (16.0 / 18.0) * 15.0 * (1.0 - lam_b4)
        @test w_t4.df2 ≈ min(15.0, 1.0 / (1.0 / nu_lrr4 + 1.0 / nu_obs4)) atol = 1e-12

        # getindex range slice and Inf/NaN show/report branches
        ts_c = TimeSeriesData([1.0 2.0; 3.0 4.0]; varnames=["a", "b"])
        mi_c = impute_multiple(ts_c; M=3, method=:kalman_trend, seed=80)
        @test length(mi_c[1:2]) == 2
        s_mi = sprint((io, x) -> report(io, x; repro=true), mi_c)
        @test occursin("0.0%", s_mi) && occursin("Reproducibility:", s_mi)
        s_p_inf = sprint(report, p_zw_inf)
        @test occursin("Inf", s_p_inf)
        s_w_cmp = sprint(show, w_inf; context=:compact => true)
        s_w_full = sprint(report, w_inf)
        @test occursin("Inf", s_w_cmp) && occursin("χ²(2) / 2", s_w_full)
    end
end
