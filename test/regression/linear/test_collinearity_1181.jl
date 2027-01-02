# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test
using MacroEconometricModels
using DataFrames, StatsAPI, LinearAlgebra, Statistics, Random, Distributions

@testset "Issue #1181: Near-Singular QR, Collinearity Expansion & Safe Diag SE" begin
    M = MacroEconometricModels

    @testset "1. Exact #1181 near-singular designs (noiseless & noisy)" begin
        # Case A: [1, 2, 3, 4, 5] vs [2, 4, 6, 8.0000001, 10]
        x_seq = [1.0, 2.0, 3.0, 4.0, 5.0]
        X_seq = hcat(ones(5), x_seq, [2.0, 4.0, 6.0, 8.0000001, 10.0])
        y_seq_0 = 1.0 .+ 3.0 .* x_seq
        y_seq_n = y_seq_0 .+ [0.1, -0.2, 0.15, -0.05, 0.0]

        for (lbl, y_vec) in (("noiseless", y_seq_0), ("noisy", y_seq_n))
            @test_throws SingularSystemError estimate_reg(y_vec, X_seq;
                                                            cov_type=:ols, collinearity=:error)
            m_ref = estimate_reg(y_vec, X_seq[:, 1:2]; cov_type=:ols)
            m_om = @test_logs (:warn, r"Collinearity detected") match_mode=:any estimate_reg(
                y_vec, X_seq; cov_type=:ols, collinearity=:omit)
            @test m_om.omitted == [false, false, true]
            @test coef(m_om)[3] == 0.0
            @test isapprox(coef(m_om)[1:2], coef(m_ref); atol=1e-10)
            @test isapprox(stderror(m_om)[1:2], stderror(m_ref); atol=1e-10)
            @test all(isfinite, stderror(m_om)[1:2])
            if lbl == "noisy"
                @test stderror(m_om)[2] > 1e-4
                @test abs(coef(m_om)[2] / stderror(m_om)[2]) < 1e4
            end
        end

        # Case B: [1, x1, 2*x1 + 1e-8] and perturbed [1, x1, 2*x1 + 1e-8 * eps]
        rng = Xoshiro(118101)
        n = 80
        x1 = randn(rng, n)
        eps_x = randn(rng, n)
        eps_y = randn(rng, n)
        X_const_shift = hcat(ones(n), x1, 2.0 .* x1 .+ 1e-8)
        X_pert = hcat(ones(n), x1, 2.0 .* x1 .+ 1e-8 .* eps_x)
        y_0 = 1.5 .+ 2.5 .* x1
        y_n = y_0 .+ 0.4 .* eps_y

        for X_bad in (X_const_shift, X_pert), y_vec in (y_0, y_n)
            @test_throws SingularSystemError estimate_reg(y_vec, X_bad;
                                                            cov_type=:hc1, collinearity=:error)
            m_ref = estimate_reg(y_vec, X_bad[:, 1:2]; cov_type=:hc1)
            m_om = @test_logs (:warn, r"Collinearity detected") match_mode=:any estimate_reg(
                y_vec, X_bad; cov_type=:hc1, collinearity=:omit)
            @test m_om.omitted == [false, false, true]
            @test coef(m_om)[3] == 0.0
            @test isapprox(coef(m_om)[1:2], coef(m_ref); atol=1e-10)
            @test isapprox(stderror(m_om)[1:2], stderror(m_ref); atol=1e-10)
            @test isapprox(m_om.f_stat, m_ref.f_stat; rtol=1e-10, atol=1e-10)
            @test isapprox(m_om.f_pval, m_ref.f_pval; atol=1e-10)
        end
    end

    @testset "2. Pure column-scale invariance (no false SingularSystemError)" begin
        rng = Xoshiro(118102)
        n = 120
        z1 = randn(rng, n)
        z1 .-= mean(z1)
        z2 = randn(rng, n)
        z2 .-= mean(z2)
        z2 .-= (dot(z1, z2) / dot(z1, z1)) .* z1
        y = 2.0 .+ 1.5 .* z1 .- 0.8 .* z2 .+ 0.3 .* randn(rng, n)

        X_base = hcat(ones(n), z1, z2)
        X_scaled = hcat(ones(n), 1e6 .* z1, z2)

        m_base = estimate_reg(y, X_base; cov_type=:ols, collinearity=:error)
        m_sc_err = estimate_reg(y, X_scaled; cov_type=:ols, collinearity=:error)
        m_sc_om = estimate_reg(y, X_scaled; cov_type=:ols, collinearity=:omit)

        for m_sc in (m_sc_err, m_sc_om)
            @test m_sc.omitted == [false, false, false]
            @test isapprox(coef(m_sc)[1], coef(m_base)[1]; rtol=1e-10)
            @test isapprox(coef(m_sc)[2] * 1e6, coef(m_base)[2]; rtol=1e-10)
            @test isapprox(coef(m_sc)[3], coef(m_base)[3]; rtol=1e-10)
            @test isapprox(stderror(m_sc)[2] * 1e6, stderror(m_base)[2]; rtol=1e-10)
            @test isapprox(coef(m_sc) ./ stderror(m_sc),
                           coef(m_base) ./ stderror(m_base); rtol=1e-10)
            @test isapprox(m_sc.r2, m_base.r2; atol=1e-12)
            @test isapprox(m_sc.f_stat, m_base.f_stat; rtol=1e-10)
            @test isapprox(m_sc.f_pval, m_base.f_pval; atol=1e-10)
        end
    end

    @testset "3. WLS-induced post-filter rank deficiency updates omitted & NaN vcov" begin
        x2 = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        x3 = [1.0, 2.0, 3.0, 4.0, 5.0, 7.0] # well-conditioned unweighted; collinear under w[6]=1e-20
        X_w = hcat(ones(6), x2, x3)
        w = [1.0, 1.0, 1.0, 1.0, 1.0, 1e-20]
        y_w = 1.0 .+ 2.0 .* x2 .+ [0.1, -0.2, 0.05, 0.1, -0.05, 0.0]

        @test_throws SingularSystemError estimate_reg(y_w, X_w; weights=w,
                                                        cov_type=:ols, collinearity=:error)
        m_w = @test_logs (:warn, r"rank-deficient QR factor") match_mode=:any estimate_reg(
            y_w, X_w; weights=w, cov_type=:ols, collinearity=:omit)
        m_w_ref = estimate_reg(y_w, X_w[:, 1:2]; weights=w, cov_type=:ols)
        @test m_w.omitted == [false, false, true]
        @test dof(m_w) == dof(m_w_ref) == 2
        @test dof_residual(m_w) == dof_residual(m_w_ref) == 4
        @test coef(m_w)[3] == 0.0
        @test vcov(m_w)[3, 3] == 0.0
        @test stderror(m_w)[3] == 0.0
        @test isapprox(coef(m_w)[1:2], coef(m_w_ref); atol=1e-8)
        @test isapprox(stderror(m_w)[1:2], stderror(m_w_ref); atol=1e-8)
        @test isapprox(confint(m_w)[1:2, :], confint(m_w_ref); atol=1e-8)
        @test isapprox(aic(m_w), -2 * loglikelihood(m_w) + 2 * (dof(m_w) + 1); atol=1e-10)
        # Zero omitted rows/cols ensure R * vcov * R' and linear-combo variances never suffer 0 * NaN
        R_keep = [1.0 0.0 0.0; 0.0 1.0 0.0]
        V_keep = R_keep * vcov(m_w) * R_keep'
        @test all(isfinite, V_keep)
        @test isapprox(V_keep, vcov(m_w_ref); atol=1e-8)
        @test isapprox(dot([0.0, 1.0, 0.0], vcov(m_w) * [0.0, 1.0, 0.0]), vcov(m_w_ref)[2, 2]; atol=1e-8)
        df_w = DataFrame(m_w)
        @test df_w.omitted == [false, false, true]
        @test isnan(df_w.std_error[3])
        @test isnan(df_w.stat[3])
        @test isnan(df_w.p_value[3])
        @test isnan(df_w.ci_lower[3])
        @test isnan(df_w.ci_upper[3])
        @test isapprox(df_w.ci_lower[1:2], confint(m_w_ref)[:, 1]; atol=1e-8)
        @test isapprox(df_w.ci_upper[1:2], confint(m_w_ref)[:, 2]; atol=1e-8)
        s_w = sprint(io -> report(io, m_w))
        @test occursin("(omitted)", s_w)
    end

    @testset "4. _safe_diag_se & RegModel/Logit/Probit/Robust stderror safety" begin
        d_test = [0.25, 0.0, -1e-16, -0.05, NaN, Inf]
        se_vec = @test_logs (:warn, r"diagonal variance estimate.*negative") match_mode=:any M._safe_diag_se(
            d_test; warn_caller="unit_probe")
        @test se_vec[1] == 0.5
        @test se_vec[2] == 0.0
        @test se_vec[3] == 0.0
        @test isnan(se_vec[4])
        @test isnan(se_vec[5])
        @test isnan(se_vec[6])

        V_test = Matrix(Diagonal([0.04, -1e-16, -0.05]))
        se_mat = M._safe_diag_se(V_test)
        @test se_mat[1] == 0.2
        @test se_mat[2] == 0.0
        @test isnan(se_mat[3])

        rng = Xoshiro(118103)
        n = 50
        X = hcat(ones(n), randn(rng, n))
        y = 1.0 .+ 2.0 .* X[:, 2] .+ 0.3 .* randn(rng, n)
        m_reg = estimate_reg(y, X)
        m_bad_reg = RegModel{Float64}(
            m_reg.y, m_reg.X, m_reg.beta, Matrix(Diagonal([0.09, -1e-16])),
            m_reg.residuals, m_reg.fitted, m_reg.ssr, m_reg.tss, m_reg.r2, m_reg.adj_r2,
            m_reg.f_stat, m_reg.f_pval, m_reg.loglik, m_reg.aic, m_reg.bic,
            m_reg.varnames, m_reg.method, m_reg.cov_type, m_reg.weights,
            m_reg.Z, m_reg.endogenous, m_reg.first_stage_f, m_reg.sargan_stat, m_reg.sargan_pval,
            m_reg.cragg_donald_f, m_reg.kleibergen_paap_f, m_reg.stock_yogo_10pct,
            m_reg.kclass_k, m_reg.kappa_hat, m_reg.omitted, m_reg.depvar)
        @test stderror(m_bad_reg) == [0.3, 0.0]

        # _ols_f_test skips omitted columns without warning and matches direct Wald formula
        m_full = estimate_reg(y, X; cov_type=:ols)
        f_full, p_full = M._ols_f_test(coef(m_full), inv(X' * X), m_full.ssr, n, 2;
                                       X=X, vcov_mat=vcov(m_full))
        f_expect = (coef(m_full)[2]^2 / vcov(m_full)[2, 2])
        @test isapprox(f_full, f_expect; rtol=1e-10)
        @test isapprox(p_full, ccdf(FDist(1, n - 2), f_expect); atol=1e-10)
        f_omit, p_omit = M._ols_f_test(vcat(coef(m_full), 0.0), zeros(3, 3), m_full.ssr, n, 3;
                                       X=hcat(X, 2.0 .* X[:, 2]),
                                       vcov_mat=hvcat((3, 3, 3), vcov(m_full)[1, 1], vcov(m_full)[1, 2], 0.0,
                                                      vcov(m_full)[2, 1], vcov(m_full)[2, 2], 0.0,
                                                      0.0, 0.0, NaN),
                                       omitted=Bool[false, false, true])
        @test isapprox(f_omit, f_full; rtol=1e-10)
        @test isapprox(p_omit, p_full; atol=1e-10)
    end

    @testset "5. Expanded collinearity= support across linear, LDV, IV & systems estimators" begin
        rng = Xoshiro(118104)
        n = 180
        x1 = randn(rng, n)
        x2 = 2.0 .* x1 .+ 1e-8 .* randn(rng, n)
        X_ref = hcat(ones(n), x1)
        X_col = hcat(ones(n), x1, x2)

        # IV (collinear exogenous control)
        z = randn(rng, n)
        z2 = randn(rng, n)
        u = randn(rng, n)
        x_end = 0.8 .* z .+ 0.3 .* z2 .+ 0.5 .* u
        y_iv = 1.0 .+ 1.2 .* x1 .+ 1.8 .* x_end .+ u
        Z_iv = hcat(ones(n), x1, z, z2)
        X_iv_ref = hcat(ones(n), x1, x_end)
        X_iv_col = hcat(ones(n), x1, x2, x_end)
        @test_throws SingularSystemError estimate_iv(y_iv, X_iv_col, Z_iv;
                                                       endogenous=[4], collinearity=:error)
        m_iv_ref = estimate_iv(y_iv, X_iv_ref, Z_iv; endogenous=[3])
        m_iv_om = @test_logs (:warn, r"Collinearity detected") match_mode=:any estimate_iv(
            y_iv, X_iv_col, Z_iv; endogenous=[4], collinearity=:omit)
        @test m_iv_om.omitted == [false, false, true, false]
        @test coef(m_iv_om)[3] == 0.0
        @test isapprox(coef(m_iv_om)[[1, 2, 4]], coef(m_iv_ref); atol=1e-8)
        @test isapprox(stderror(m_iv_om)[[1, 2, 4]], stderror(m_iv_ref); atol=1e-8)

        # Robust regression (:m and :mm)
        y_lin = 1.0 .+ 1.5 .* x1 .+ 0.4 .* randn(rng, n)
        for meth in (:m, :mm)
            @test_throws SingularSystemError estimate_robust(y_lin, X_col;
                                                             method=meth, seed=11,
                                                             collinearity=:error)
            m_r_ref = estimate_robust(y_lin, X_ref; method=meth, seed=11, n_resample=100)
            m_r_om = @test_logs (:warn, r"Collinearity detected") match_mode=:any estimate_robust(
                y_lin, X_col; method=meth, seed=11, n_resample=100, collinearity=:omit)
            @test coef(m_r_om)[3] == 0.0
            @test isapprox(coef(m_r_om)[1:2], coef(m_r_ref); atol=1e-8)
            @test isapprox(stderror(m_r_om)[1:2], stderror(m_r_ref); atol=1e-8)
            @test dof(m_r_om) == dof(m_r_ref) == 2
            @test dof_residual(m_r_om) == dof_residual(m_r_ref) == n - 2
            @test isapprox(confint(m_r_om)[1:2, :], confint(m_r_ref); atol=1e-8)
            df_r_om = DataFrame(m_r_om)
            @test isapprox(df_r_om.ci_lower[1:2], confint(m_r_ref)[:, 1]; atol=1e-8)
            @test isapprox(df_r_om.ci_upper[1:2], confint(m_r_ref)[:, 2]; atol=1e-8)
            @test isnan(df_r_om.std_error[3])
            @test occursin("(omitted)", sprint(io -> report(io, m_r_om)))
        end

        # Quantile regression (single-tau and multi-tau)
        @test_throws SingularSystemError estimate_qreg(y_lin, X_col, 0.5; collinearity=:error)
        m_q_ref = estimate_qreg(y_lin, X_ref, 0.5; cov_type=:iid)
        m_q_om = @test_logs (:warn, r"Collinearity detected") match_mode=:any estimate_qreg(
            y_lin, X_col, 0.5; cov_type=:iid, collinearity=:omit)
        @test coef(m_q_om)[3] == 0.0
        @test isapprox(coef(m_q_om)[1:2], coef(m_q_ref); atol=1e-8)
        @test isapprox(stderror(m_q_om)[1:2], stderror(m_q_ref); atol=1e-8)
        @test dof(m_q_om) == dof(m_q_ref) == 2
        @test dof_residual(m_q_om) == dof_residual(m_q_ref) == n - 2
        @test isapprox(confint(m_q_om)[1:2, :], confint(m_q_ref); atol=1e-8)
        df_q_om = DataFrame(m_q_om)
        @test isapprox(df_q_om.ci_lower[1:2], confint(m_q_ref)[:, 1]; atol=1e-8)
        @test isnan(df_q_om.std_error[3])
        m_q2_ref = estimate_qreg(y_lin, X_ref, [0.25, 0.75]; cov_type=:iid)
        m_q2_om = @test_logs (:warn, r"Collinearity detected") match_mode=:any estimate_qreg(
            y_lin, X_col, [0.25, 0.75]; cov_type=:iid, collinearity=:omit)
        @test dof(m_q2_om) == dof(m_q2_ref) == 2
        @test dof_residual(m_q2_om) == dof_residual(m_q2_ref) == n - 2
        @test isapprox(confint(m_q2_om)[[1, 2, 4, 5], :], confint(m_q2_ref); atol=1e-8)
        df_q2_om = DataFrame(m_q2_om)
        @test isapprox(df_q2_om.ci_lower[[1, 2, 4, 5]], confint(m_q2_ref)[:, 1]; atol=1e-8)
        @test isnan(df_q2_om.std_error[3])
        @test isnan(df_q2_om.std_error[6])
        s_q2 = sprint(io -> report(io, m_q2_om))
        @test occursin("(omitted)", s_q2)

        # Logit & Probit — DoF, AIC, test_lr, confint, report header, margins & odds ratios
        p_bin = 1.0 ./ (1.0 .+ exp.(-(0.2 .+ 1.0 .* x1)))
        y_bin = Float64.(rand(rng, n) .< p_bin)
        X_const = ones(n, 1)
        for est in (estimate_logit, estimate_probit)
            @test_throws SingularSystemError est(y_bin, X_col; collinearity=:error)
            m_b_small = est(y_bin, X_const)
            m_b_ref = est(y_bin, X_ref)
            m_b_om = @test_logs (:warn, r"Collinearity detected") match_mode=:any est(
                y_bin, X_col; collinearity=:omit)
            @test coef(m_b_om)[3] == 0.0
            @test isapprox(coef(m_b_om)[1:2], coef(m_b_ref); atol=1e-8)
            @test isapprox(stderror(m_b_om)[1:2], stderror(m_b_ref); atol=1e-8)
            @test dof(m_b_om) == dof(m_b_ref) == 2
            @test dof_residual(m_b_om) == dof_residual(m_b_ref) == n - 2
            @test isapprox(aic(m_b_om), aic(m_b_ref); atol=1e-8)
            @test isapprox(aic(m_b_om), -2 * loglikelihood(m_b_om) + 2 * dof(m_b_om); atol=1e-8)
            lr_om = test_lr(m_b_small, m_b_om)
            lr_ref = test_lr(m_b_small, m_b_ref)
            @test lr_om.df == lr_ref.df == 1
            @test isapprox(lr_om.statistic, lr_ref.statistic; atol=1e-8)
            @test isapprox(confint(m_b_om)[1:2, :], confint(m_b_ref); atol=1e-8)
            df_b_om = DataFrame(m_b_om)
            @test isapprox(df_b_om.ci_lower[1:2], confint(m_b_ref)[:, 1]; atol=1e-8)
            @test isnan(df_b_om.std_error[3])
            s_b_om = sprint(io -> report(io, m_b_om))
            @test occursin("(omitted)", s_b_om)
            @test occursin("LR χ²(1)", s_b_om)

            # Marginal effects: omitted row is NaN across all 6 fields, kept matches ref
            for tp in (:ame, :mem, :mer)
                at_kw = tp === :mer ? Dict(2 => 0.0) : nothing
                me_ref = marginal_effects(m_b_ref; type=tp, at=at_kw)
                me_om = marginal_effects(m_b_om; type=tp, at=at_kw)
                @test isnan(me_om.effects[3])
                @test isnan(me_om.se[3])
                @test isnan(me_om.z_stat[3])
                @test isnan(me_om.p_values[3])
                @test isnan(me_om.ci_lower[3])
                @test isnan(me_om.ci_upper[3])
                @test isapprox(me_om.effects[2], me_ref.effects[2]; atol=1e-8)
                @test isapprox(me_om.se[2], me_ref.se[2]; atol=1e-8)
                df_me_om = DataFrame(me_om)
                @test nrow(df_me_om) == 1
                @test df_me_om.term == ["x2"]
                @test isapprox(df_me_om.estimate[1], me_ref.effects[2]; atol=1e-8)
            end

            if est === estimate_logit
                or_ref = odds_ratio(m_b_ref)
                or_om = odds_ratio(m_b_om)
                @test isnan(or_om.or[3])
                @test isnan(or_om.se[3])
                @test isnan(or_om.ci_lower[3])
                @test isnan(or_om.ci_upper[3])
                @test isapprox(or_om.or[1:2], or_ref.or; atol=1e-8)
                @test isapprox(or_om.se[1:2], or_ref.se; atol=1e-8)
                df_or_om = DataFrame(or_om)
                @test isnan(df_or_om.ratio[3])
                @test isnan(df_or_om.std_error[3])
                @test isnan(df_or_om.ci_lower[3])
                @test isnan(df_or_om.ci_upper[3])
                @test all(isnan, confint(or_om; level=0.95)[3, :])
                @test occursin("—", sprint(show, or_om))
            end
        end

        # Poisson & NegBin — DoF, AIC, test_lr, IRR & marginal effects
        mu_c = exp.(0.3 .+ 0.5 .* x1)
        y_cnt = Float64.(rand.(rng, Poisson.(mu_c)))
        for (est, k_extra) in ((estimate_poisson, 0), (estimate_negbin, 1))
            @test_throws SingularSystemError est(y_cnt, X_col; collinearity=:error)
            m_c_small = est(y_cnt, X_const)
            m_c_ref = est(y_cnt, X_ref)
            m_c_om = @test_logs (:warn, r"Collinearity detected") match_mode=:any est(
                y_cnt, X_col; collinearity=:omit)
            @test coef(m_c_om)[3] == 0.0
            @test isapprox(coef(m_c_om)[1:2], coef(m_c_ref); atol=1e-6)
            @test isapprox(stderror(m_c_om)[1:2], stderror(m_c_ref); atol=1e-5)
            @test dof(m_c_om) == dof(m_c_ref) == 2 + k_extra
            @test dof_residual(m_c_om) == dof_residual(m_c_ref) == n - (2 + k_extra)
            @test isapprox(aic(m_c_om), aic(m_c_ref); atol=1e-5)
            @test isapprox(aic(m_c_om), -2 * loglikelihood(m_c_om) + 2 * dof(m_c_om); atol=1e-5)
            lr_om = test_lr(m_c_small, m_c_om)
            lr_ref = test_lr(m_c_small, m_c_ref)
            @test lr_om.df == lr_ref.df == 1
            @test isapprox(lr_om.statistic, lr_ref.statistic; atol=1e-5)
            @test isapprox(confint(m_c_om)[1:2, :], confint(m_c_ref); atol=1e-5)
            s_c_om = sprint(io -> report(io, m_c_om))
            @test occursin("(omitted)", s_c_om)
            @test occursin(est === estimate_poisson ? "Wald χ²(1)" : "LR χ²(1)", s_c_om)

            irr_ref = incidence_rate_ratio(m_c_ref)
            irr_om = incidence_rate_ratio(m_c_om)
            @test isnan(irr_om.or[3])
            @test isnan(irr_om.se[3])
            @test isnan(irr_om.ci_lower[3])
            @test isnan(irr_om.ci_upper[3])
            @test isapprox(irr_om.or[1:2], irr_ref.or; atol=1e-6)
            df_irr_om = DataFrame(irr_om)
            @test isnan(df_irr_om.ratio[3])
            @test isnan(df_irr_om.std_error[3])
            @test isnan(df_irr_om.ci_lower[3])
            @test isnan(df_irr_om.ci_upper[3])

            me_c_ref = marginal_effects(m_c_ref)
            me_c_om = marginal_effects(m_c_om)
            @test isnan(me_c_om.effects[3])
            @test isnan(me_c_om.se[3])
            @test isnan(me_c_om.z_stat[3])
            @test isnan(me_c_om.p_values[3])
            @test isnan(me_c_om.ci_lower[3])
            @test isnan(me_c_om.ci_upper[3])
            @test isapprox(me_c_om.effects[2], me_c_ref.effects[2]; atol=1e-6)
            @test isapprox(me_c_om.se[2], me_c_ref.se[2]; atol=1e-5)
            @test nrow(DataFrame(me_c_om)) == 1
        end

        # Tobit & TruncReg — DoF (+1 sigma), AIC, test_lr, report header & marginal effects
        y_tob = max.(0.4 .+ 1.2 .* x1 .+ 0.6 .* randn(rng, n), 0.0)
        @test_throws SingularSystemError estimate_tobit(y_tob, X_col; collinearity=:error)
        m_t_small = estimate_tobit(y_tob, X_const)
        m_t_ref = estimate_tobit(y_tob, X_ref)
        m_t_om = @test_logs (:warn, r"Collinearity detected") match_mode=:any estimate_tobit(
            y_tob, X_col; collinearity=:omit)
        @test coef(m_t_om)[3] == 0.0
        @test isapprox(coef(m_t_om)[1:2], coef(m_t_ref); atol=1e-8)
        @test isapprox(stderror(m_t_om)[1:2], stderror(m_t_ref); atol=1e-8)
        @test dof(m_t_om) == dof(m_t_ref) == 3
        @test dof_residual(m_t_om) == dof_residual(m_t_ref) == n - 3
        @test isapprox(aic(m_t_om), aic(m_t_ref); atol=1e-8)
        @test isapprox(aic(m_t_om), -2 * loglikelihood(m_t_om) + 2 * dof(m_t_om); atol=1e-8)
        @test test_lr(m_t_small, m_t_om).df == 1
        @test isapprox(confint(m_t_om)[1:2, :], confint(m_t_ref); atol=1e-8)
        s_t_om = sprint(io -> report(io, m_t_om))
        @test occursin("(omitted)", s_t_om)
        @test occursin("Wald χ²(1)", s_t_om)
        me_t_ref = marginal_effects(m_t_ref)
        me_t_om = marginal_effects(m_t_om)
        @test isnan(me_t_om.effects[3])
        @test isnan(me_t_om.se[3])
        @test isnan(me_t_om.p_values[3])
        @test isapprox(me_t_om.effects[2], me_t_ref.effects[2]; atol=1e-8)
        @test isapprox(me_t_om.se[2], me_t_ref.se[2]; atol=1e-8)
        @test nrow(DataFrame(me_t_om)) == 1

        keep_tr = y_tob .> 0.0
        @test_throws SingularSystemError estimate_truncreg(y_tob[keep_tr], X_col[keep_tr, :];
                                                             lower=0.0, collinearity=:error)
        m_tr_small = estimate_truncreg(y_tob[keep_tr], X_const[keep_tr, :]; lower=0.0)
        m_tr_ref = estimate_truncreg(y_tob[keep_tr], X_ref[keep_tr, :]; lower=0.0)
        m_tr_om = @test_logs (:warn, r"Collinearity detected") match_mode=:any estimate_truncreg(
            y_tob[keep_tr], X_col[keep_tr, :]; lower=0.0, collinearity=:omit)
        @test coef(m_tr_om)[3] == 0.0
        @test isapprox(coef(m_tr_om)[1:2], coef(m_tr_ref); atol=1e-8)
        @test isapprox(stderror(m_tr_om)[1:2], stderror(m_tr_ref); atol=1e-8)
        @test dof(m_tr_om) == dof(m_tr_ref) == 3
        @test dof_residual(m_tr_om) == dof_residual(m_tr_ref) == count(keep_tr) - 3
        @test isapprox(aic(m_tr_om), aic(m_tr_ref); atol=1e-8)
        @test isapprox(aic(m_tr_om), -2 * loglikelihood(m_tr_om) + 2 * dof(m_tr_om); atol=1e-8)
        @test test_lr(m_tr_small, m_tr_om).df == 1
        @test isapprox(confint(m_tr_om)[1:2, :], confint(m_tr_ref); atol=1e-8)
        s_tr_om = sprint(io -> report(io, m_tr_om))
        @test occursin("(omitted)", s_tr_om)
        @test occursin("Wald χ²(1)", s_tr_om)

        # SUR & 3SLS — DoF, dof_residual, confint, DataFrame & report
        w2 = randn(rng, n)
        y_s1 = 1.0 .+ 1.5 .* x1 .+ 0.3 .* randn(rng, n)
        y_s2 = -0.5 .+ 0.9 .* w2 .+ 0.3 .* randn(rng, n)
        eqs_ref = [(y_s1, X_ref, ["c", "x1"]), (y_s2, hcat(ones(n), w2), ["c", "w2"])]
        eqs_col = [(y_s1, X_col, ["c", "x1", "x2"]), (y_s2, hcat(ones(n), w2), ["c", "w2"])]
        @test_throws SingularSystemError estimate_sur(eqs_col; collinearity=:error)
        @test_throws ArgumentError estimate_sur(eqs_col;
                                                restrict=(ones(1, 5), [0.0]),
                                                collinearity=:omit)
        m_sur_ref = estimate_sur(eqs_ref)
        m_sur_om = @test_logs (:warn, r"Collinearity detected") match_mode=:any estimate_sur(
            eqs_col; collinearity=:omit)
        @test m_sur_om.betas[1][3] == 0.0
        @test isapprox(m_sur_om.betas[1][1:2], m_sur_ref.betas[1]; atol=1e-8)
        @test isapprox(m_sur_om.ses[1][1:2], m_sur_ref.ses[1]; atol=1e-8)
        @test dof(m_sur_om) == dof(m_sur_ref) == 4
        @test dof_residual(m_sur_om) == dof_residual(m_sur_ref) == 2 * n - 4
        @test isapprox(confint(m_sur_om)[[1, 2, 4, 5], :], confint(m_sur_ref); atol=1e-8)
        df_sur_om = DataFrame(m_sur_om)
        @test isapprox(df_sur_om.ci_lower[[1, 2, 4, 5]], confint(m_sur_ref)[:, 1]; atol=1e-8)
        @test isnan(df_sur_om.std_error[3])
        @test occursin("(omitted)", sprint(io -> report(io, m_sur_om)))

        Z_sys = hcat(ones(n), x1, w2, z)
        @test_throws SingularSystemError estimate_3sls(eqs_col, Z_sys; collinearity=:error)
        m_3s_ref = estimate_3sls(eqs_ref, Z_sys)
        m_3s_om = @test_logs (:warn, r"Collinearity detected") match_mode=:any estimate_3sls(
            eqs_col, Z_sys; collinearity=:omit)
        @test m_3s_om.betas[1][3] == 0.0
        @test isapprox(m_3s_om.betas[1][1:2], m_3s_ref.betas[1]; atol=1e-8)
        @test isapprox(m_3s_om.ses[1][1:2], m_3s_ref.ses[1]; atol=1e-8)
        @test dof(m_3s_om) == dof(m_3s_ref) == 4
        @test dof_residual(m_3s_om) == dof_residual(m_3s_ref) == 2 * n - 4
        @test isapprox(confint(m_3s_om)[[1, 2, 4, 5], :], confint(m_3s_ref); atol=1e-8)
        df_3s_om = DataFrame(m_3s_om)
        @test isapprox(df_3s_om.ci_lower[[1, 2, 4, 5]], confint(m_3s_ref)[:, 1]; atol=1e-8)
        @test isnan(df_3s_om.std_error[3])
        @test occursin("(omitted)", sprint(io -> report(io, m_3s_om)))

        # Noiseless full-rank fits preserve full dof == k (never falsely flagged omitted)
        @test M._infer_omitted_mask(X_ref, [1.0, 0.0], zeros(2, 2)) == falses(2)
        @test M._infer_omitted_mask(X_ref, [1.0 1.0; 0.0 0.0], zeros(2, 2)) == falses(2)
        @test M._infer_omitted_mask(X_col, [1.0, 2.0, 0.5], Diagonal([0.1, 0.2, 0.3])) == falses(3)
        @test M._infer_system_omitted_masks([[1.0, 0.0], [2.0, 3.0]],
                                            [[0.0, 0.0], [0.0, 0.0]],
                                            zeros(4, 4)) == [falses(2), falses(2)]
        y_noiseless_eq1 = 1.0 .+ 2.0 .* x1
        m_sur_nl = estimate_sur([(y_noiseless_eq1, X_ref, ["c", "x1"]),
                                 (y_s2, hcat(ones(n), w2), ["c", "w2"])])
        @test dof(m_sur_nl) == 4
        y_zero_beta = 1.0 .+ 0.0 .* x1
        m_reg_nl = estimate_reg(y_zero_beta, X_ref; cov_type=:ols)
        @test dof(m_reg_nl) == 2
        @test m_reg_nl.omitted == [false, false]
    end

    @testset "6. MIPooledModel report conf_level forwarding" begin
        rng = Xoshiro(118105)
        n = 60
        X1 = hcat(ones(n), randn(rng, n))
        X2 = hcat(ones(n), randn(rng, n))
        y1 = 1.0 .+ 2.0 .* X1[:, 2] .+ 0.5 .* randn(rng, n)
        y2 = 1.0 .+ 2.0 .* X2[:, 2] .+ 0.5 .* randn(rng, n)
        mp = pool_mi([estimate_reg(y1, X1), estimate_reg(y2, X2)])
        io90 = IOBuffer()
        report(io90, mp; conf_level=0.90)
        s90 = String(take!(io90))
        io95 = IOBuffer()
        report(io95, mp; conf_level=0.95)
        s95 = String(take!(io95))
        @test occursin("Lower 90%", s90)
        @test occursin("Lower 95%", s95)
        @test s90 != s95
    end

    @testset "7. _safe_diag_se parity on ThresholdModel, VARModel & Mincer-Zarnowitz" begin
        rng = Xoshiro(118106)
        n = 100
        q_th = randn(rng, n)
        x_th = randn(rng, n)
        X_th = hcat(ones(n), x_th)
        y_th = [q_th[i] <= 0.0 ? (1.0 + 0.5 * x_th[i]) : (-1.0 + 2.0 * x_th[i]) for i in 1:n] .+
               0.2 .* randn(rng, n)
        m_th = estimate_threshold(y_th, X_th, q_th; linearity=false)
        m1 = q_th .<= m_th.gamma
        m2 = .!m1
        r1 = y_th[m1] .- X_th[m1, :] * m_th.beta1
        r2 = y_th[m2] .- X_th[m2, :] * m_th.beta2
        se1_ref = sqrt.((dot(r1, r1) / (count(m1) - 2)) .* diag(inv(X_th[m1, :]' * X_th[m1, :])))
        se2_ref = sqrt.((dot(r2, r2) / (count(m2) - 2)) .* diag(inv(X_th[m2, :]' * X_th[m2, :])))
        @test isapprox(m_th.se1, se1_ref; rtol=1e-10)
        @test isapprox(m_th.se2, se2_ref; rtol=1e-10)

        Y_v = randn(rng, 60, 2)
        m_var = estimate_var(Y_v, 1)
        @test isapprox(stderror(m_var), M._safe_diag_se(vcov(m_var)); rtol=1e-12)
        @test isapprox(stderror(m_var), sqrt.(diag(vcov(m_var))); rtol=1e-12)
        # Verify stderror(::VARModel) delegates to _safe_diag_se (no raw sqrt(diag) throw)
        m_var_zero = VARModel(m_var.Y, m_var.p, m_var.B, zeros(size(m_var.U)),
                              zeros(2, 2), m_var.aic, m_var.bic, m_var.hqic,
                              m_var.varnames, m_var.dates)
        @test all(==(0.0), stderror(m_var_zero))
        @test any(l -> occursin("_safe_diag_se", l),
                  filter(l -> occursin("StatsAPI.stderror(model::VARModel)", l),
                         readlines(joinpath(TEST_ROOT, "..", "src", "multivariate", "var", "estimation.jl"))))

        fc = randn(rng, 50)
        actual = 0.2 .+ 0.9 .* fc .+ 0.3 .* randn(rng, 50)
        mz0 = test_mincer_zarnowitz(actual, fc; lags=0)
        mz2 = test_mincer_zarnowitz(actual, fc; lags=2, kernel=:bartlett)
        @test all(isfinite, mz0.se)
        @test all(>(0.0), mz0.se)
        @test all(isfinite, mz2.se)
        @test all(>(0.0), mz2.se)
    end
end
