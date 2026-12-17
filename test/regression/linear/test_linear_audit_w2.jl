# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# AUD-W2 (#1109): Linear regression, IV/k-class F-test, Anderson-Rubin two-way FE DoF,
# wild cluster bootstrap PanelRegModel fixes, WLS/IV diagnostics & stability, selection,
# penalized validation, and quantile :robust alias regression tests.

using Test
using MacroEconometricModels
using LinearAlgebra
using Statistics
using Random
using Distributions
using DataFrames

const _M = MacroEconometricModels

@testset "AUD-W2 Linear Regression & Diagnostics" begin

    @testset "B6: estimate_reg & estimate_iv joint F-test honors cov_type & k-class" begin
        rng = Xoshiro(1109201)
        G = 20
        n_per = 10
        n = G * n_per
        cl = repeat(1:G, inner=n_per)
        coords = rand(rng, n, 2) .* 5.0
        x1 = randn(rng, n)
        x2 = randn(rng, n)
        g_eff = repeat(randn(rng, G), inner=n_per)
        # Strong heteroskedasticity + within-cluster correlation
        u = (0.4 .+ 2.0 .* abs.(x1)) .* randn(rng, n) .+ 1.2 .* g_eff
        X = hcat(ones(n), x1, x2)
        y = 1.0 .+ 0.8 .* x1 .- 0.6 .* x2 .+ u

        m_ols = estimate_reg(y, X; cov_type=:ols)
        m_hc3 = estimate_reg(y, X; cov_type=:hc3)
        m_cl  = estimate_reg(y, X; cov_type=:cluster, clusters=cl)
        m_con = estimate_reg(y, X; cov_type=:conley, coords=coords, cutoff=1.0)

        for (m, df2_exp) in ((m_ols, n - 3), (m_hc3, n - 3), (m_cl, G - 1), (m_con, n - 3))
            b_s = coef(m)[2:3]
            V_s = vcov(m)[2:3, 2:3]
            f_hand = dot(b_s, inv(V_s) * b_s) / 2.0
            @test m.f_stat ≈ f_hand rtol=1e-10
            @test m.f_pval ≈ ccdf(FDist(2, df2_exp), f_hand) atol=1e-12
        end
        # F-statistics must strictly vary across covariance estimators under het/clustering
        @test !isapprox(m_ols.f_stat, m_hc3.f_stat; rtol=1e-2)
        @test !isapprox(m_ols.f_stat, m_cl.f_stat; rtol=1e-2)

        # No-intercept model: F tests all k columns and show prints F(k, n - k)
        X_ni = hcat(x1, x2)
        y_ni = 0.8 .* x1 .- 0.6 .* x2 .+ u
        m_ni = estimate_reg(y_ni, X_ni; cov_type=:hc1, varnames=["x1", "x2"])
        f_ni = dot(coef(m_ni), inv(vcov(m_ni)) * coef(m_ni)) / 2.0
        @test m_ni.f_stat ≈ f_ni rtol=1e-10
        s_ni = sprint(show, m_ni)
        @test occursin("F(2, $(n - 2))", s_ni)

        # IV / LIML / Fuller F-test honors robust/cluster/k-class vcov_mat
        rng = Xoshiro(1109202)
        z1 = randn(rng, n); z2 = randn(rng, n); w1 = randn(rng, n)
        v = 0.5 .* g_eff .+ randn(rng, n)
        x_end = 0.8 .* z1 .+ 0.6 .* z2 .+ v
        u_iv = 0.6 .* v .+ (0.5 .+ 2.0 .* abs.(z1)) .* randn(rng, n) .+ g_eff
        y_iv = 1.0 .+ 1.2 .* w1 .+ 1.8 .* x_end .+ u_iv
        X_iv = hcat(ones(n), w1, x_end)
        Z_iv = hcat(ones(n), w1, z1, z2)

        for meth in (:tsls, :liml, :fuller)
            for (ct, cl_arg, df2_e) in ((:ols, nothing, n - 3),
                                        (:hc3, nothing, n - 3),
                                        (:cluster, cl, G - 1))
                m_iv = estimate_iv(y_iv, X_iv, Z_iv; endogenous=[3], method=meth,
                                   cov_type=ct, clusters=cl_arg)
                b_s = coef(m_iv)[2:3]
                V_s = vcov(m_iv)[2:3, 2:3]
                f_iv_hand = dot(b_s, inv(V_s) * b_s) / 2.0
                @test m_iv.f_stat ≈ f_iv_hand rtol=1e-10
                @test m_iv.f_pval ≈ ccdf(FDist(2, df2_e), f_iv_hand) atol=1e-12
                @test isnan(m_iv.loglik) && isnan(m_iv.aic) && isnan(m_iv.bic)
            end
        end
    end

    @testset "B4: Anderson-Rubin :twoway entity-nested Ve uses df_absorb = 0" begin
        rng = Xoshiro(1109203)
        N_ent = 16
        T_per = 4
        n = N_ent * T_per
        ent = repeat(1:N_ent, inner=T_per)
        per = repeat(1:T_per, outer=N_ent)
        alpha_i = randn(rng, N_ent)
        w_it = randn(rng, n)
        z_it = Vector{Float64}(undef, n)
        x_it = Vector{Float64}(undef, n)
        y_it = Vector{Float64}(undef, n)
        beta_true = 1.5
        for i in 1:n
            ai = alpha_i[ent[i]]
            v = randn(rng)
            u = 0.5 * v + randn(rng)
            z = 0.6 * ai + randn(rng)
            x = 0.9 * z + 0.3 * w_it[i] + v
            z_it[i] = z; x_it[i] = x
            y_it[i] = ai + 0.4 * w_it[i] + beta_true * x + u
        end
        pd = xtset(DataFrame(id=ent, t=per, y=y_it, w=w_it, x=x_it, z=z_it), :id, :t)
        pm_fe = estimate_panel_iv(pd, :y, [:w], [:x], [:z]; model=:fe, cov_type=:cluster)

        ar_tw = test_anderson_rubin(pm_fe, beta_true; cov_type=:twoway)

        # Independent hand calculation of entity-nested two-way AR statistic:
        # df_e = n - m (entity FE nested in entity clusters => df_absorb = 0 for Ve)
        # df_nonnested = n - m - N_ent (entity FE NOT nested in time or pair clusters)
        y_t, X_t, Z_t, endog_t, _, _, _, _, _, df_abs, _ = _M._ar_unpack(pm_fe)
        Zb, W, q = _M._ar_excluded_basis(X_t, Z_t, endog_t)
        m_inst = _M._ar_inst_rank(W, q)
        @test df_abs == N_ent
        ytil = y_t .- X_t[:, endog_t] * [beta_true]
        ytil_p = _M._partial_out(ytil, W)
        gamma = Zb' * ytil_p
        resid = ytil_p .- Zb * gamma
        Ve, Ge = _M._ar_cluster_meat(Zb, resid, ent)
        Vt, Gt = _M._ar_cluster_meat(Zb, resid, per)
        Vet, Get = _M._ar_cluster_meat(Zb, resid, [(ent[i], per[i]) for i in 1:n])
        V_ref = (Ge / (Ge - 1) * (n - 1) / (n - m_inst)) .* Ve .+
                (Gt / (Gt - 1) * (n - 1) / (n - m_inst - N_ent)) .* Vt .-
                (Get / (Get - 1) * (n - 1) / (n - m_inst - N_ent)) .* Vet
        V_ref = 0.5 .* (V_ref .+ V_ref')
        F_ev = eigen(Symmetric(V_ref))
        if any(<(0.0), F_ev.values)
            V_ref = Matrix{Float64}(F_ev.vectors * Diagonal(max.(F_ev.values, 1e-12)) * F_ev.vectors')
            V_ref = 0.5 .* (V_ref .+ V_ref')
        end
        stat_ref = dot(gamma, inv(V_ref) * gamma) / q
        @test ar_tw.statistic ≈ stat_ref rtol=1e-10

        # Non-nested external clusters keep df_absorb = N_ent on Ve
        non_nested_cl = mod1.(1:n, 5)
        ar_nn = test_anderson_rubin(pm_fe, beta_true; cov_type=:twoway, clusters=non_nested_cl)
        stat_nn_ref, _, _ = _M._ar_stat(y_t, X_t[:, endog_t], W, Zb, [beta_true], :twoway, m_inst;
                                        clusters=non_nested_cl, df_absorb=N_ent, time_ids=per,
                                        entity_nested=false)
        @test ar_nn.statistic ≈ stat_nn_ref rtol=1e-10
    end

    @testset "B10-B13 & G5: wild_cluster_bootstrap PanelRegModel (n_absorbed, omitted, ar1_rho, n > k)" begin
        rng = Xoshiro(1109204)
        N_ent = 8
        T_per = 12
        n = N_ent * T_per
        ent = repeat(1:N_ent, inner=T_per)
        per = repeat(1:T_per, outer=N_ent)
        x1 = randn(rng, n)
        x_const = repeat(randn(rng, N_ent), inner=T_per)   # time-invariant => omitted in FE
        # AR(1) errors within entity
        u = zeros(n)
        for g in 1:N_ent
            idx = findall(==(g), ent)
            u[idx[1]] = randn(rng)
            for j in 2:T_per
                u[idx[j]] = 0.6 * u[idx[j - 1]] + sqrt(0.64) * randn(rng)
            end
        end
        y = repeat(randn(rng, N_ent), inner=T_per) .+ 0.7 .* x1 .+ u

        # 1. Omitted collinear column in PanelRegModel
        pd_om = xtset(DataFrame(id=ent, t=per, y=y, x1=x1, x_const=x_const), :id, :t)
        pm_om = _M._suppress_warnings(() -> estimate_panel_reg(pd_om, :y, [:x1, :x_const]; model=:fe))
        @test pm_om.omitted == [false, true]
        @test_throws ArgumentError wild_cluster_bootstrap(pm_om, :x_const, 0.0; ci=false, rng=Xoshiro(1))
        b_om = wild_cluster_bootstrap(pm_om, :x1, 0.0; ci=false, rng=Xoshiro(1))
        pm_clean = estimate_panel_reg(pd_om, :y, [:x1]; model=:fe)
        b_cl = wild_cluster_bootstrap(pm_clean, :x1, 0.0; ci=false, rng=Xoshiro(1))
        @test b_om.t_stat ≈ b_cl.t_stat atol=1e-10
        @test b_om.p_value ≈ b_cl.p_value atol=1e-12

        # 2. Two-way FE non-nested n_absorbed = T - 1 when clustering on entity
        pm_tw = estimate_panel_reg(pd_om, :y, [:x1]; model=:fe, twoway=true)
        b_tw = wild_cluster_bootstrap(pm_tw, :x1, 0.0; ci=false, rng=Xoshiro(1))
        ug = sort(unique(ent)); ut = sort(unique(per))
        y_tw = similar(y); X_tw = similar(reshape(x1, :, 1))
        _M._twoway_demean!(y_tw, X_tw, y, reshape(x1, :, 1), ent, per, ug, ut)
        b_tw_ref = _M._wild_cluster_bootstrap(y_tw, X_tw, ["x1"], ent, 1, 0.0;
                                              n_absorbed=T_per - 1, ci=false, rng=Xoshiro(1))
        @test b_tw.t_stat ≈ b_tw_ref.t_stat atol=1e-10
        # Strictly differs from ignoring n_absorbed = 0
        b_tw_zero = _M._wild_cluster_bootstrap(y_tw, X_tw, ["x1"], ent, 1, 0.0;
                                               n_absorbed=0, ci=false, rng=Xoshiro(1))
        @test !isapprox(b_tw.t_stat, b_tw_zero.t_stat; rtol=1e-3)

        # 3. Prais-Winsten FE (ar1_rho !== nothing): honors weighted within-demeaning
        pm_pw = estimate_panel_reg(pd_om, :y, [:x1]; model=:fe, ar1=:common)
        @test pm_pw.ar1_rho !== nothing
        b_pw = wild_cluster_bootstrap(pm_pw, :x1, 0.0; ci=false, rng=Xoshiro(1))
        @test b_pw.estimate ≈ coef(pm_pw)[1] atol=1e-10
        d_pw = _M._prais_winsten_fe_weights(ent, per, ug, pm_pw.ar1_rho)
        y_pwdm, _ = _M._weighted_within_demean(Vector{Float64}(pm_pw.y), d_pw, ent, ug)
        X_pwdm, _ = _M._weighted_within_demean_matrix(Matrix{Float64}(pm_pw.X), d_pw, ent, ug)
        b_pw_ref = _M._wild_cluster_bootstrap(y_pwdm, X_pwdm, ["x1"], ent, 1, 0.0;
                                              ci=false, rng=Xoshiro(1))
        @test b_pw.t_stat ≈ b_pw_ref.t_stat atol=1e-10

        # 4. Underdetermined n <= k guard
        @test_throws ArgumentError _M._wild_cluster_bootstrap(
            ones(3), randn(Xoshiro(1), 3, 3), ["a", "b", "c"], [1, 1, 2], 1, 0.0; ci=false)
    end

    @testset "B10-B13: WLS honoring & IV guards in diagnostics.jl and stability.jl" begin
        rng = Xoshiro(1109205)
        n = 80
        x1 = randn(rng, n)
        x2 = 0.6 .* x1 .+ randn(rng, n)
        w = 0.4 .+ 3.0 .* rand(rng, n)
        sw = sqrt.(w)
        X = hcat(ones(n), x1, x2)
        y = 1.0 .+ 1.5 .* x1 .- 0.8 .* x2 .+ (randn(rng, n) ./ sw)

        m_wls = estimate_reg(y, X; weights=w, cov_type=:ols, varnames=["const", "x1", "x2"])
        m_ols = estimate_reg(y, X; cov_type=:ols, varnames=["const", "x1", "x2"])
        m_tr  = estimate_reg(sw .* y, sw .* X; cov_type=:ols, varnames=["const", "x1", "x2"])

        # VIF honors WLS weights (differs from unweighted OLS VIF)
        v_wls = vif(m_wls)
        v_ols = vif(m_ols)
        @test !isapprox(v_wls, v_ols; rtol=1e-3)
        # Hand-check weighted VIF for x1 via weighted R^2 of x1 on [1, x2]
        b_x1 = (sw .* hcat(ones(n), x2)) \ (sw .* x1)
        r_x1 = sw .* (x1 .- hcat(ones(n), x2) * b_x1)
        x1bar_w = dot(w, x1) / sum(w)
        tss_x1 = sum(w[i] * (x1[i] - x1bar_w)^2 for i in 1:n)
        @test v_wls[1] ≈ 1.0 / (1.0 - (1.0 - dot(r_x1, r_x1) / tss_x1)) rtol=1e-10

        # Heteroskedasticity tests use standardized weighted residuals √w · e
        rw = sw .* m_wls.residuals
        @test test_white(m_wls).statistic ≈ test_white(rw, X).statistic rtol=1e-12
        @test test_breusch_pagan(m_wls).statistic ≈ test_breusch_pagan(rw, X).statistic rtol=1e-12
        @test test_glejser(m_wls).statistic ≈ test_glejser(rw, X).statistic rtol=1e-12
        @test test_harvey(m_wls).statistic ≈ test_harvey(rw, X).statistic rtol=1e-12
        @test test_breusch_godfrey(m_wls; lags=2).statistic ≈
              test_breusch_godfrey(m_tr; lags=2).statistic rtol=1e-12

        # Stability & influence diagnostics on WLS match transformed OLS identically
        rr_wls = recursive_residuals(m_wls)
        rr_tr  = recursive_residuals(m_tr)
        @test rr_wls ≈ rr_tr atol=1e-10
        @test dot(rr_wls, rr_wls) ≈ m_wls.ssr rtol=1e-10
        @test test_cusum(m_wls).stat_path ≈ test_cusum(m_tr).stat_path atol=1e-10
        @test test_cusumsq(m_wls).stat_path ≈ test_cusumsq(m_tr).stat_path atol=1e-10
        @test test_chow(m_wls, 40; type=:breakpoint).statistic ≈
              test_chow(m_tr, 40; type=:breakpoint).statistic rtol=1e-10
        @test test_chow(m_wls, 60; type=:forecast).statistic ≈
              test_chow(m_tr, 60; type=:forecast).statistic rtol=1e-10
        inf_wls = influence_stats(m_wls)
        inf_tr  = influence_stats(m_tr)
        @test inf_wls.hat ≈ inf_tr.hat atol=1e-10
        @test inf_wls.cooksd ≈ inf_tr.cooksd atol=1e-10
        @test inf_wls.dfbetas ≈ inf_tr.dfbetas atol=1e-10

        # IV RegModel rejected cleanly across diagnostics & stability
        z = randn(rng, n)
        xe = 0.8 .* z .+ randn(rng, n)
        m_iv = estimate_iv(1.0 .+ 2.0 .* xe .+ randn(rng, n), hcat(ones(n), xe),
                           hcat(ones(n), z); endogenous=[2])
        @test_throws ArgumentError vif(m_iv)
        @test_throws ArgumentError test_white(m_iv)
        @test_throws ArgumentError test_breusch_pagan(m_iv)
        @test_throws ArgumentError test_glejser(m_iv)
        @test_throws ArgumentError test_harvey(m_iv)
        @test_throws ArgumentError test_breusch_godfrey(m_iv)
        @test_throws ArgumentError test_reset(m_iv)
        @test_throws ArgumentError recursive_residuals(m_iv)
        @test_throws ArgumentError test_cusum(m_iv)
        @test_throws ArgumentError test_cusumsq(m_iv)
        @test_throws ArgumentError test_chow(m_iv, 40)
        @test_throws ArgumentError influence_stats(m_iv)
    end

    @testset "G5 & H5: selection n > k, penalized _validate_data, quantile :robust alias" begin
        rng = Xoshiro(1109206)
        # 1. select_variables enforces n > k across all 5 methods (including :forward & :bidirectional)
        X_sq = hcat(ones(5), randn(rng, 5, 4))
        y_sq = randn(rng, 5)
        for meth in (:forward, :backward, :bidirectional, :best_subset, :gets)
            @test_throws ArgumentError select_variables(y_sq, X_sq; method=meth)
        end

        # 2. estimate_elastic_net / lasso / ridge reject NaN & Inf via DataValidationError
        Xp = randn(rng, 40, 3)
        yp = Xp * [1.0, -0.5, 0.2] .+ 0.2 .* randn(rng, 40)
        yp_nan = copy(yp); yp_nan[3] = NaN
        Xp_inf = copy(Xp); Xp_inf[5, 2] = Inf
        @test_throws DataValidationError estimate_elastic_net(yp_nan, Xp; alpha=0.5, lambda=0.1)
        @test_throws DataValidationError estimate_lasso(yp, Xp_inf; lambda=0.1)
        @test_throws DataValidationError estimate_ridge(yp_nan, Xp; lambda=0.1)

        # 3. estimate_qreg accepts cov_type=:robust as exact alias for :sandwich
        Xq = hcat(ones(120), randn(rng, 120, 2))
        yq = Xq * [1.0, 2.0, -1.0] .+ randn(rng, 120)
        mq_s = estimate_qreg(yq, Xq, 0.5; cov_type=:sandwich)
        mq_r = estimate_qreg(yq, Xq, 0.5; cov_type=:robust)
        @test mq_r.se_type === :sandwich
        @test coef(mq_r) ≈ coef(mq_s) atol=1e-12
        @test vcov(mq_r) ≈ vcov(mq_s) atol=1e-12
    end
end
