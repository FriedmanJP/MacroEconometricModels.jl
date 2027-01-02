# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using DataFrames
using LinearAlgebra
using MacroEconometricModels
using Random
using Statistics
using StatsAPI
using Tables
using Test

const _MEM = MacroEconometricModels

@testset "Reporting & Tables v2.2.2 Regression Gates" begin

    @testset "EMP-048 & EMP-049: volatility coef_table uses delta-method stderror & coefnames" begin
        rng = Xoshiro(401)
        T_obs = 400
        y_g = zeros(T_obs)
        h = fill(1.0, T_obs)
        for t in 2:T_obs
            h[t] = 0.05 + 0.12 * y_g[t - 1]^2 + 0.80 * h[t - 1]
            y_g[t] = sqrt(h[t]) * randn(rng)
        end

        m_arch = estimate_arch(y_g, 1)
        m_garch = estimate_garch(y_g, 1, 1)
        m_egarch = estimate_egarch(y_g, 1, 1)
        m_gjr = estimate_gjr_garch(y_g, 1, 1)
        m_igarch = estimate_igarch(y_g, 1, 1)
        m_aparch = estimate_aparch(y_g, 1, 1; fix_delta=2.0)
        m_figarch = estimate_figarch(y_g, 1, 1; trunc_lag=120, max_iter=200)
        m_fiegarch = estimate_fiegarch(y_g, 1, 1; trunc_lag=120, max_iter=200)
        m_cgarch = estimate_cgarch(y_g; max_iter=200)
        m_gmidas = estimate_garch_midas(y_g; K=4, m=10, max_iter=200)

        for m in (m_arch, m_garch, m_egarch, m_gjr, m_igarch, m_aparch,
                  m_figarch, m_fiegarch, m_cgarch, m_gmidas)
            ct = coef_table(m)
            se_raw = Float64.(stderror(m))
            @test ct.term == coefnames(m)
            @test ct.estimate ≈ coef(m) atol=1e-12
            @test all(i -> (se_raw[i] <= 0.0 || !isfinite(se_raw[i])) ?
                           (isnan(ct.std_error[i]) && isnan(ct.ci_lower[i]) && isnan(ct.ci_upper[i])) :
                           (isfinite(ct.std_error[i]) && isapprox(ct.std_error[i], se_raw[i]; atol=1e-12)),
                      eachindex(ct.std_error))
            @test Tables.istable(typeof(m))
        end

        ct_ap = coef_table(m_aparch)
        @test isnan(ct_ap.std_error[end])
        @test isnan(ct_ap.ci_lower[end])
        @test isnan(ct_ap.ci_upper[end])

        @test all(isfinite, coef_table(m_arch).std_error)
        @test all(isfinite, coef_table(m_igarch).std_error)
        @test coef_table(m_figarch).term[end] == "d"
        @test coef_table(m_fiegarch).term[end] == "d"
        @test isapprox(coef_table(m_garch).std_error[2], Float64(stderror(m_garch)[2]); atol=1e-12)
        @test isapprox(coef_table(m_figarch).std_error[end], Float64(stderror(m_figarch)[end]); atol=1e-12)

        # MGARCH (CCC empty params + DCC non-empty params)
        Y_mg = hcat(y_g[1:200], 0.5 .* y_g[1:200] .+ 0.8 .* randn(rng, 200))
        m_ccc = estimate_ccc(Y_mg)
        m_dcc = estimate_dcc(Y_mg)
        @test nrow(DataFrame(m_ccc)) == 0
        ct_dcc = coef_table(m_dcc)
        @test ct_dcc.term == coefnames(m_dcc)
        @test ct_dcc.estimate ≈ coef(m_dcc) atol=1e-12
        @test ct_dcc.std_error ≈ stderror(m_dcc) atol=1e-12

        # SVModel with leverage + Student-t includes rho and nu rows
        m_sv = estimate_sv(y_g[1:120]; n_draws=60, burnin=30, dist=:student_t, leverage=true, rng=rng)
        df_sv = DataFrame(m_sv)
        @test df_sv.parameter == coefnames(m_sv)
        @test "rho" in df_sv.parameter
        @test "nu" in df_sv.parameter
        @test df_sv.mean ≈ coef(m_sv) atol=1e-12
        @test df_sv.std ≈ stderror(m_sv) atol=1e-12
    end

    @testset "EMP-059 & EMP-060: MSModel & MIDASModel coef_table parity" begin
        rng = Xoshiro(501)
        gnp = load_example(:gnp_hamilton).data[:, 1]
        m_ms_ar = estimate_ms_ar(gnp, 2; k_regimes=2, max_iter=150)
        df_ar = DataFrame(m_ms_ar)
        @test count(==("mu"), df_ar.term) == 2
        @test !("x_1" in df_ar.term)
        @test all(isfinite, df_ar.std_error[df_ar.term .== "mu"])
        @test df_ar.std_error[df_ar.term .== "mu"] ≈ m_ms_ar.se_coefs[1, :] atol=1e-12
        ar_rows = df_ar[startswith.(df_ar.term, "ar"), :]
        @test nrow(ar_rows) == 2
        @test all(ar_rows.regime .== 0)
        @test ar_rows.estimate ≈ m_ms_ar.ar atol=1e-12
        @test ar_rows.std_error ≈ m_ms_ar.se_ar atol=1e-12

        X_ms = hcat(ones(120), randn(rng, 120))
        y_ms = 0.5 .* X_ms[:, 2] .+ randn(rng, 120)
        m_ms_reg = estimate_ms(y_ms, X_ms; k_regimes=2, xnames=["const", "x1"], max_iter=150)
        df_reg = DataFrame(m_ms_reg)
        @test !("mu" in df_reg.term)
        @test count(==("const"), df_reg.term) == 2
        @test count(==("x1"), df_reg.term) == 2

        T_m = 100
        m_freq = 3
        K_hf = 6
        x_hf = randn(rng, T_m * m_freq + K_hf)
        w_t = [exp(-0.3 * k) for k in 1:K_hf]
        w_t ./= sum(w_t)
        y_mid = [1.0 + 2.0 * sum(w_t[k] * x_hf[t * m_freq + K_hf - k + 1] for k in 1:K_hf) +
                 0.3 * randn(rng) for t in 1:T_m]
        m_mid = estimate_midas(y_mid, x_hf[(K_hf + 1):end]; m=m_freq, K=K_hf, weights=:expalmon)
        df_mid = DataFrame(m_mid)
        @test nrow(df_mid) == length(coef(m_mid))
        @test df_mid.term == coefnames(m_mid)
        @test df_mid.estimate ≈ coef(m_mid) atol=1e-12
        @test df_mid.std_error ≈ stderror(m_mid) atol=1e-12
        ci_mid = confint(m_mid; level=default_ci_level(m_mid))
        @test df_mid.ci_lower ≈ ci_mid[:, 1] atol=1e-12
        @test df_mid.ci_upper ≈ ci_mid[:, 2] atol=1e-12
    end

    @testset "EMP-066: NARDLMultipliers, ARDLLongRun (68%) & CointRegModel (:t)" begin
        rng = Xoshiro(606)
        nm = _MEM.NARDLMultipliers{Float64}(
            [0, 1, 2], [1], ["oil"],
            [0.2 0.5 0.8], [-0.1 -0.3 -0.4], [0.3 0.8 1.2],
            [0.1 0.3 0.6], [0.3 0.7 1.0],
            [-0.2 -0.5 -0.6], [0.0 -0.1 -0.2],
            [0.1 0.5 0.8], [0.5 1.1 1.6],
            [0.9], [-0.5], 50, 0.90,
        )
        @test Tables.istable(_MEM.NARDLMultipliers)
        df_nm = DataFrame(nm)
        @test nrow(df_nm) == 3
        @test df_nm.horizon == [0, 1, 2]
        @test df_nm.m_pos ≈ [0.2, 0.5, 0.8]
        @test df_nm.m_neg ≈ [-0.1, -0.3, -0.4]

        lr = _MEM.ARDLLongRun{Float64}([1.5, -0.4], [0.2, 0.1], 0.5, ["x1", "x2"])
        ct_lr = coef_table(lr)
        @test default_ci_level(lr) == DEFAULT_CI_MACRO
        @test ct_lr.ci_upper .- ct_lr.ci_lower ≈ 2 .* _MEM._conf_z(DEFAULT_CI_MACRO) .* lr.se atol=1e-12

        T_c = 60
        x_rw = cumsum(randn(rng, T_c))
        y_c = 1.0 .+ 2.0 .* x_rw .+ 0.3 .* randn(rng, T_c)
        cr = estimate_cointreg(y_c, reshape(x_rw, :, 1); method=:fmols)
        df_cr = DataFrame(cr)
        ci_cr = confint(cr; level=default_ci_level(cr))
        @test df_cr.ci_lower ≈ ci_cr[:, 1] atol=1e-12
        @test df_cr.ci_upper ≈ ci_cr[:, 2] atol=1e-12
    end

    @testset "EMP-072, EMP-078 & EMP-082: VAR dof SE, PVAR intercept, VECM mu/trend" begin
        rng = Xoshiro(702)
        Y_v = randn(rng, 60, 4)
        mv = estimate_var(Y_v, 4; varnames=["y1", "y2", "y3", "y4"])
        df_v = DataFrame(mv)
        @test df_v.std_error ≈ Float64.(stderror(mv)) atol=1e-12
        ci95 = confint(mv; level=0.95)
        @test coef_table(mv; conf_level=0.95).ci_lower ≈ ci95[:, 1] atol=1e-12
        io_v = IOBuffer()
        report(io_v, mv)
        txt_v = String(take!(io_v))
        @test occursin(_MEM._fmt(stderror(mv)[1]), txt_v)

        N_g = 25
        T_p = 8
        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)
        y1 = randn(rng, N_g * T_p)
        y2 = randn(rng, N_g * T_p)
        pd = xtset(DataFrame(id=ids, t=ts, y1=y1, y2=y2), :id, :t)
        m_sys = estimate_pvar(pd, 1; system_instruments=true, system_constant=true)
        df_sys = DataFrame(m_sys)
        @test _MEM._INTERCEPT_LABEL in df_sys.term
        @test !("coef_1" in df_sys.term)
        @test nrow(df_sys) == length(m_sys.Phi)

        Y_vc = dgp_vecm(rng; T=120).Y
        vc = estimate_vecm(Y_vc, 2; rank=1, deterministic=:trend, varnames=["a", "b", "c"])
        df_vc = DataFrame(vc)
        @test "alpha" in df_vc.block
        @test "beta" in df_vc.block
        @test "mu" in df_vc.block
        @test "trend" in df_vc.block
        @test df_vc.estimate[df_vc.block .== "mu"] ≈ vc.mu atol=1e-12
        @test df_vc.estimate[df_vc.block .== "trend"] ≈ vc.trend atol=1e-12
    end

    @testset "EMP-090: Part-7 Tables.istable (16 types), SVAR/SVARMA SEs & LMS/LL conf_level" begin
        rng = Xoshiro(900)
        part7_types = (
            ICASVARResult, NonGaussianMLResult, NonGaussianGMMResult, LewisTVVResult,
            MarkovSwitchingSVARResult, GARCHSVARResult, SmoothTransitionSVARResult,
            ExternalVolatilitySVARResult, SVSVARResult, MaxShareResult,
            AriasSVARResult, UhligSVARResult, BayesianSetIdentifiedSVAR,
            SignIdentifiedSet, RobustBayesResult, IdentifiabilityTestResult,
        )
        for T_p7 in part7_types
            @test Tables.istable(T_p7)
        end

        Y3 = randn(rng, 100, 3)
        vm3 = estimate_var(Y3, 1; varnames=["y1", "y2", "y3"])
        pat = recursive_pattern(3)
        svar = estimate_svar(vm3, pat)
        df_sv = DataFrame(svar)
        @test "std_error" in names(df_sv)
        @test "ci_lower" in names(df_sv)
        if svar.se !== nothing
            @test isequal(df_sv.std_error, vcat(vec(Float64.(svar.se[:, 1:3])),
                                                vec(Float64.(svar.se[:, 4:6]))))
        end

        ica = _MEM.ICASVARResult{Float64}(Matrix(1.0I, 2, 2), Matrix(1.0I, 2, 2),
            Matrix(1.0I, 2, 2), randn(rng, 10, 2), :fastica, true, 5, 1.0,
            ["s1", "s2"], 0.01 .* Matrix(1.0I, 4, 4), fill(0.1, 2, 2))
        df_ica = DataFrame(ica)
        @test nrow(df_ica) == 4
        @test df_ica.std_error ≈ fill(0.1, 4) atol=1e-12
        @test all(isfinite, df_ica.ci_upper)

        ngml = _MEM.NonGaussianMLResult{Float64}(Matrix(1.0I, 2, 2), Matrix(1.0I, 2, 2),
            randn(rng, 10, 2), :student_t, -10.0, -12.0, Dict{Symbol,Any}(),
            0.04 .* Matrix(1.0I, 4, 4), fill(0.2, 2, 2), true, 10, 28.0, 35.0, ["s1", "s2"])
        @test DataFrame(ngml).std_error ≈ fill(0.2, 4) atol=1e-12

        nggmm = _MEM.NonGaussianGMMResult{Float64}(Matrix(1.0I, 2, 2), Matrix(1.0I, 2, 2),
            ones(4), 0.04 .* Matrix(1.0I, 4, 4), fill(0.2, 2, 2), 1.2, 0.5,
            :default, :two_step, randn(rng, 10, 2), ["y1", "y2"], ["s1", "s2"])
        @test nrow(DataFrame(nggmm)) == 4

        ltvv = _MEM.LewisTVVResult{Float64}(Matrix(1.0I, 2, 2), Matrix(1.0I, 2, 2),
            ones(4), 0.04 .* Matrix(1.0I, 4, 4), fill(0.2, 2, 2), 1.0, 0.6,
            2, [1, 2], :two_step, true, 5, false, 0.9, "ok", randn(rng, 10, 2), ["y1", "y2"], ["s1", "s2"])
        @test nrow(DataFrame(ltvv)) == 4

        ms_sv = _MEM.MarkovSwitchingSVARResult{Float64}(Matrix(1.0I, 2, 2), Matrix(1.0I, 2, 2),
            [Matrix(1.0I, 2, 2)], [ones(2)], fill(1.0, 10, 1), ones(1, 1), -5.0,
            true, 5, 1, fill(0.1, 2, 2), 0.01 .* Matrix(1.0I, 4, 4), 0.9, randn(rng, 10, 2),
            ["s1", "s2"], [Matrix(1.0I, 2, 2)])
        @test nrow(DataFrame(ms_sv)) == 4

        g_sv = _MEM.GARCHSVARResult{Float64}(Matrix(1.0I, 2, 2), Matrix(1.0I, 2, 2),
            ones(2, 3), ones(10, 2), randn(rng, 10, 2), -5.0, true, 5,
            fill(0.1, 2, 2), 0.01 .* Matrix(1.0I, 4, 4), ["s1", "s2"])
        @test nrow(DataFrame(g_sv)) == 4

        st_sv = _MEM.SmoothTransitionSVARResult{Float64}(Matrix(1.0I, 2, 2), Matrix(1.0I, 2, 2),
            [Matrix(1.0I, 2, 2)], [ones(2)], 2.0, 0.0, zeros(10), fill(0.5, 10),
            -5.0, true, 5, fill(0.1, 2, 2), 0.01 .* Matrix(1.0I, 4, 4), randn(rng, 10, 2), ["s1", "s2"])
        @test nrow(DataFrame(st_sv)) == 4

        ev_sv = _MEM.ExternalVolatilitySVARResult{Float64}(Matrix(1.0I, 2, 2), Matrix(1.0I, 2, 2),
            [Matrix(1.0I, 2, 2)], [ones(2)], [collect(1:10)], -5.0,
            fill(0.1, 2, 2), 0.01 .* Matrix(1.0I, 4, 4), randn(rng, 10, 2), ["s1", "s2"])
        @test nrow(DataFrame(ev_sv)) == 4

        sv_res = _MEM.SVSVARResult{Float64}(Matrix(1.0I, 2, 2), [zeros(2, 2)], zeros(2),
            zeros(2), fill(0.9, 2), fill(0.1, 2), trues(2), zeros(10, 2), [-1.0],
            true, 5, "ok", ["y1", "y2"], ["s1", "s2"])
        @test nrow(DataFrame(sv_res)) == 4

        ms_r = identify_max_share(vm3; target=1, horizons=0:4)
        @test nrow(DataFrame(ms_r)) == 9

        restr = SVARRestrictions(3; signs=[sign_restriction(1, 1, :positive; horizon=0)])
        uhl = identify_uhlig(vm3, restr, 4; n_starts=2)
        @test nrow(DataFrame(uhl)) == 4 * 3 * 3

        draws4 = randn(rng, 20, 4, 2, 2)
        sset = _MEM.SignIdentifiedSet{Float64}(Matrix{Float64}[], draws4, 20, 40, 0.5,
            ["y1", "y2"], ["s1", "s2"], fill(0.05, 20), 20.0, 1.0, nothing)
        @test nrow(DataFrame(sset)) == 4 * 2 * 2
        ct_ss68 = coef_table(sset; conf_level=0.68)
        ct_ss95 = coef_table(sset; conf_level=0.95)
        @test all(ct_ss95.ci_upper .- ct_ss95.ci_lower .>= ct_ss68.ci_upper .- ct_ss68.ci_lower)

        ar_res = _MEM.AriasSVARResult{Float64}(Matrix{Float64}[], draws4, fill(0.05, 20),
            0.5, restr, 20.0, 1.0, ["y1", "y2"], ["s1", "s2"], 0, 0, 0.1, 0.0)
        @test nrow(DataFrame(ar_res)) == 4 * 2 * 2

        bs_res = _MEM.BayesianSetIdentifiedSVAR{Float64}(Matrix{Float64}[], draws4, fill(0.05, 20),
            20.0, restr, ["y1", "y2"], 0, 0, zeros(4, 2, 2, 2), zeros(4, 2, 2),
            [0.5], 1.0, 0, Int[], nothing)
        @test nrow(DataFrame(bs_res)) == 4 * 2 * 2

        rb_res = _MEM.RobustBayesResult{Float64}(zeros(3, 2, 2), ones(3, 2, 2),
            fill(-0.2, 3, 2, 2), fill(1.2, 3, 2, 2), zeros(3, 2, 2), ones(3, 2, 2),
            0.8, 0.0, 0.90, ["y1", "y2"], ["s1", "s2"])
        @test nrow(DataFrame(rb_res)) == 3 * 2 * 2

        id_t = _MEM.IdentifiabilityTestResult{Float64}(:wald, 5.2, 0.02, true, Dict{Symbol,Any}())
        @test DataFrame(id_t).identified == [true]

        # SVARMAModel SEs
        svma = _MEM.SVARMAModel{Float64}(
            randn(rng, 40, 2), 0, 0, zeros(2), zeros(2, 2, 0), zeros(2, 2, 0),
            Matrix(1.0I, 2, 2), randn(rng, 40, 2), Float64[], Float64[],
            :fundamental, :none, [:normal, :normal], [Float64[], Float64[]],
            -10.0, 32.0, 40.0, ["y1", "y2"], ["s1", "s2"], true, :ml,
            0.01 .* Matrix(1.0I, 6, 6), fill(0.1, 6),
        )
        df_svma = DataFrame(svma)
        @test df_svma.std_error ≈ fill(0.1, 6) atol=1e-12
        @test all(isfinite, df_svma.ci_lower)

        # LMSSVARResult & LanneLuotoGMMResult honor conf_level
        vm2 = estimate_var(randn(rng, 80, 2), 1; varnames=["x1", "x2"])
        lms_r = _MEM.LMSSVARResult{Float64}(
            Matrix(1.0I, 2, 2), Matrix(1.0I, 2, 2), ones(2), Matrix(1.0I, 2, 2),
            vm2.B, vm2, randn(rng, 79, 2), randn(rng, 79, 2),
            [:student_t, :student_t], [[5.0], [5.0]], zeros(10),
            -10.0, -12.0, 0.01 .* Matrix(1.0I, 10, 10),
            fill(0.1, 2, 2), fill(0.1, 2, 2), fill(0.1, 2), fill(0.1, 3, 2),
            :pml, :sandwich, true, 10, 40.0, 60.0, ["s1", "s2"], nothing,
        )
        ct_l68 = coef_table(lms_r; conf_level=0.68)
        ct_l95 = coef_table(lms_r; conf_level=0.95)
        @test all(ct_l95.ci_upper .- ct_l95.ci_lower .> ct_l68.ci_upper .- ct_l68.ci_lower)
        @test all(isfinite, ct_l95.p_value)

        ll_r = _MEM.LanneLuotoGMMResult{Float64}(
            Matrix(1.0I, 2, 2), Matrix(1.0I, 2, 2), Matrix(1.0I, 2, 2),
            ones(2), fill(5.0, 2), [zeros(2, 2)], vm2.B, Matrix(1.0I, 2, 2),
            vm2, randn(rng, 79, 2), zeros(4), 0.01 .* Matrix(1.0I, 4, 4),
            fill(0.1, 2, 2), fill(0.1, 4), Matrix(1.0I, 4, 4), Matrix(1.0I, 4, 4),
            Matrix(1.0I, 4, 4), zeros(4), 1.0, 0.5, 1, 5, 4, 4, true,
            Tuple{Int,Int}[], Tuple{Int,Int}[], nothing, :b, :two_step,
            :bartlett, 2, true, 5, ["x1", "x2"], ["s1", "s2"], nothing,
        )
        ct_g68 = coef_table(ll_r; conf_level=0.68)
        ct_g95 = coef_table(ll_r; conf_level=0.95)
        @test all(ct_g95.ci_upper .- ct_g95.ci_lower .> ct_g68.ci_upper .- ct_g68.ci_lower)
        @test all(isfinite, ct_g95.p_value)
    end

    @testset "EMP-096, EMP-098, EMP-100, EMP-101, EMP-103, EMP-109: LP/Factor/Nowcast/FAVAR" begin
        rng = Xoshiro(960)
        Y3 = randn(rng, 120, 3)
        lp = estimate_lp(Y3, 1, 4; lags=1, varnames=["GDP", "CPI", "FFR"])
        ir_lp = irf(lp; conf_level=0.95)
        df_lp = DataFrame(lp)
        @test all(isfinite, df_lp.std_error)
        @test df_lp.std_error ≈ vec(permutedims(ir_lp.se)) atol=1e-12
        @test all(isfinite, df_lp.p_value)
        @test all(isfinite, df_lp.ci_lower)

        io_lp = IOBuffer()
        show(io_lp, ir_lp)
        txt_lp = String(take!(io_lp))
        @test occursin("95% CI excludes zero", txt_lp)
        @test !occursin("68% CI excludes zero", txt_lp)

        Z_iv = randn(rng, 120, 1)
        lp_iv = estimate_lp_iv(Y3, 1, Z_iv, 4; lags=1, varnames=["GDP", "CPI", "FFR"])
        @test all(isfinite, DataFrame(lp_iv).std_error)

        lp_st = estimate_state_lp(Y3, 1, randn(rng, 120), 3; lags=1, varnames=["GDP", "CPI", "FFR"])
        @test all(isfinite, DataFrame(lp_st).std_error)

        # EMP-103: LPForecast subset & permuted response_vars
        fc_sub = _MEM.LPForecast{Float64}(randn(rng, 3, 2), zeros(3, 2), ones(3, 2), fill(0.2, 3, 2),
            3, [2, 3], 1, zeros(3), 0.68, :analytical, ["GDP", "CPI", "FFR"], nothing)
        @test unique(long_table(fc_sub).variable) == ["CPI", "FFR"]
        fc_perm = _MEM.LPForecast{Float64}(randn(rng, 3, 3), zeros(3, 3), ones(3, 3), fill(0.2, 3, 3),
            3, [3, 1, 2], 1, zeros(3), 0.68, :analytical, ["GDP", "CPI", "FFR"], nothing)
        @test unique(long_table(fc_perm).variable) == ["FFR", "GDP", "CPI"]

        # EMP-098: 0-based QFMICResult & AhnHorensteinResult + GDFM selection types
        ic = _MEM.QFMICResult{Float64}(0.5, 3, [0.8, 0.4, 0.1], 0.2, 2,
            [1.0, 0.7, 0.5, 0.45], [0.9, 0.6, 0.5, 0.55], [0.95, 0.65, 0.55, 0.6],
            [0.85, 0.55, 0.48, 0.52], 2, 2, 2)
        df_ic = DataFrame(ic)
        @test df_ic.r == [0, 1, 2, 3]
        @test isnan(df_ic.sigma_sq[1])
        @test df_ic.sigma_sq[2:4] ≈ [0.8, 0.4, 0.1] atol=1e-12
        @test df_ic.IC1 ≈ ic.IC1 atol=1e-12

        ah = _MEM.AhnHorensteinResult{Float64}([3.0, 1.5, 0.5, 0.4], 4.0,
            [1.33, 2.0, 3.0, 1.25], [1.1, 1.8, 2.5, 1.0], 2, 2, 3, 80, 10)
        df_ah = DataFrame(ah)
        @test df_ah.k == [0, 1, 2, 3]
        @test df_ah.eigenvalue == [4.0, 3.0, 1.5, 0.5]
        @test df_ah.er ≈ ah.er atol=1e-12

        bnq = _MEM.BaiNgQResult{Float64}(1, 1, [0.5, 0.2], [0.4, 0.1], 0.3, 2)
        hl = _MEM.HallinLiskaResult{Float64}(1, [1, 1], [0.1, 0.2], [0.0, 0.0], (0.1, 0.2), 0.0, ones(Int, 2, 2), :p1)
        aw = _MEM.AmengualWatsonResult(1, 1, 1, 2, 2)
        for x in (bnq, hl, aw)
            @test Tables.istable(typeof(x))
            @test nrow(DataFrame(x)) >= 1
        end

        # EMP-100: VBQuantileFAVARPosterior uncertainty_bounds from loadings_draws
        ld_draws = [randn(rng, 25, 4, 1) .+ 1.0, randn(rng, 25, 4, 1) .- 1.0]
        qvar_m = _MEM.QuantileVARModel{Float64}(
            [Matrix(1.0I, 2, 2), Matrix(1.0I, 2, 2)],
            [zeros(3, 2), zeros(3, 2)],
            [randn(rng, 39, 2), randn(rng, 39, 2)],
            [ones(3, 2), ones(3, 2)],
            [0.9, 0.1], [1, 2], randn(rng, 40, 2), 1, ["f1", "k1"], nothing)
        vb = _MEM.VBQuantileFAVARPosterior{Float64}(
            qvar_m, [randn(rng, 40, 1), randn(rng, 40, 1)],
            [ones(4, 1), -ones(4, 1)], [zeros(4, 1), zeros(4, 1)],
            [zeros(4), zeros(4)], [zeros(40, 1, 1), zeros(40, 1, 1)],
            [[Matrix(1.0I, 3, 3)], [Matrix(1.0I, 3, 3)]],
            [zeros(25, 2, 2), zeros(25, 2, 2)], [zeros(25, 3, 2), zeros(25, 3, 2)],
            ld_draws, [zeros(25, 4, 1), zeros(25, 4, 1)],
            [0.9, 0.1], randn(rng, 40, 4), randn(rng, 40, 1), [4], 1, 1, 1,
            true, [true, true], [5, 5], ["x1", "x2", "x3", "x4"], ["f1", "k1"], nothing,
        )
        lo_vb, hi_vb = uncertainty_bounds(vb)
        @test length(lo_vb) == 2
        @test all(lo_vb[1] .< hi_vb[1])
        @test all(lo_vb[2] .< hi_vb[2])
        vb_single = _MEM.VBQuantileFAVARPosterior{Float64}(
            qvar_m, [randn(rng, 40, 1)], [ones(4, 1)], [zeros(4, 1)], [zeros(4)],
            [zeros(40, 1, 1)], [[Matrix(1.0I, 3, 3)]], [zeros(25, 2, 2)], [zeros(25, 3, 2)],
            [ld_draws[1]], [zeros(25, 4, 1)], [0.5], randn(rng, 40, 4), randn(rng, 40, 1),
            [4], 1, 1, 1, true, [true], [5], ["x1", "x2", "x3", "x4"], ["f1", "k1"], nothing,
        )
        lo_s, hi_s = uncertainty_bounds(vb_single)
        @test all(lo_s[1] .< hi_s[1])

        # EMP-101: NowcastForecast single-target varnames + NowcastDFM/BVAR varnames
        nf1 = _MEM.NowcastForecast{Float64}([1.2, 1.4], 2, 5, ["GDP"], nothing, Quarterly)
        @test DataFrame(nf1).variable == ["GDP", "GDP"]
        nc_dfm = _MEM.NowcastDFM{Float64}(
            ones(4, 2), zeros(4, 1), ones(2, 1), ones(1, 1), ones(1, 1), Matrix(1.0I, 2, 2),
            zeros(2), ones(2), zeros(1), ones(1, 1), 1, 1, ones(Int, 2, 1), -1.0, 2,
            1, 1, :iid, ones(4, 2), true, 2, nothing, ["IP", "GDP"],
        )
        @test Set(DataFrame(nc_dfm).variable) == Set(["IP", "GDP"])
        nc_bv = _MEM.NowcastBVAR{Float64}(
            ones(4, 2), zeros(3, 2), Matrix(1.0I, 2, 2), 0.2, 1.0, 1.0, 2.0, 1, -1.0,
            1, 1, ones(4, 2), true, 1.0, :minnesota, nothing, ["IP", "GDP"],
        )
        @test Set(DataFrame(nc_bv).variable) == Set(["IP", "GDP"])

        # EMP-109: StructuralDFM, MontielOleaPfluegerF, LPIVARBand
        X_dfm = randn(rng, 80, 6)
        sdfm = estimate_structural_dfm(X_dfm, 2; r=2, p=1, varnames=["v$i" for i in 1:6],
                                       shock_names=["s1", "s2"])
        @test Tables.istable(typeof(sdfm))
        df_sdfm = DataFrame(sdfm)
        @test Set(df_sdfm.variable) == Set(["v$i" for i in 1:6])
        @test Set(df_sdfm.shock) == Set(["s1", "s2"])

        mop = _MEM.MontielOleaPfluegerF{Float64}(25.0, 15.0, 0.1, false, 2, 1, 30.0)
        @test Tables.istable(_MEM.MontielOleaPfluegerF)
        @test DataFrame(mop).f_effective == [25.0]

        lp_ar = lp_iv_ar_band(lp_iv; n_grid=21)
        @test Tables.istable(typeof(lp_ar))
        @test nrow(DataFrame(lp_ar)) == (lp_iv.horizon + 1) * length(lp_iv.response_vars)
    end

    @testset "EMP-114, EMP-121, EMP-122, EMP-128, EMP-129, EMP-132, EMP-135, EMP-138, EMP-149" begin
        rng = Xoshiro(1140)
        X = hcat(ones(80), randn(rng, 80, 2))
        y = X * [1.0, 0.5, -0.5] .+ randn(rng, 80)
        m_ols = estimate_reg(y, X; varnames=["const", "x1", "x2"])
        m_las = estimate_lasso(y, X[:, 2:3]; lambda=0.2, varnames=["x1", "x2"])
        io_cmp = IOBuffer()
        report(io_cmp, m_ols, m_las; labels=["OLS", "LASSO"])
        txt_cmp = String(take!(io_cmp))
        @test !occursin("(1.0000)", txt_cmp)

        # EMP-122: MultinomialMarginalEffects keeps all J categories & respects me.conf_level
        Xo = randn(rng, 200, 2)
        zo = 0.8 .* Xo[:, 1] .- 0.6 .* Xo[:, 2] .+ randn(rng, 200)
        yo = [z < -0.5 ? 1 : (z < 0.5 ? 2 : 3) for z in zo]
        m_ord = estimate_ologit(yo, Xo; varnames=["x1", "x2"])
        me95 = marginal_effects(m_ord; conf_level=0.95)
        df_me = DataFrame(me95)
        lt_me = long_table(me95)
        @test nrow(df_me) == nrow(lt_me)
        @test isapprox(sum(df_me[df_me.variable .== "x1", :estimate]), 0.0; atol=1e-10)

        # EMP-129: KernelRegression uncertainty_bounds uses default_ci_level (0.90)
        kr = estimate_kernel_reg(y, X[:, 2])
        lo_kr, hi_kr = uncertainty_bounds(kr)
        @test hi_kr .- lo_kr ≈ 2 .* _MEM._conf_z(default_ci_level(kr)) .* kr.se atol=1e-12

        # EMP-129: LPFEVD point_estimate honors bias_correction == false
        fevd_raw = fill(0.3, 2, 2, 3)
        fevd_bc = fill(0.4, 2, 2, 3)
        lpf_off = _MEM.LPFEVD{Float64}(fevd_raw, fevd_bc, fill(0.05, 2, 2, 3),
            fill(0.2, 2, 2, 3), fill(0.4, 2, 2, 3), :r2, 3, 50, 0.68, false,
            ["y1", "y2"], ["s1", "s2"], 50, 50, 0)
        @test point_estimate(lpf_off) == fevd_raw
        @test long_table(lpf_off).value == vec(fevd_raw)

        # EMP-132: Callaway-Sant'Anna coef_table honors uniform width > 0.90
        mp = load_example(:mpdta)
        did_cs = estimate_did(mp, :lemp, :first_treat; method=:callaway_santanna, conf_level=0.90)
        ct90 = coef_table(did_cs; conf_level=0.90)
        ct95 = coef_table(did_cs; conf_level=0.95)
        ci95_cs = confint(did_cs; level=0.95)
        @test isapprox(ct95.ci_lower, ci95_cs[:, 1]; atol=1e-12, nans=true)
        @test isapprox(ct95.ci_upper, ci95_cs[:, 2]; atol=1e-12, nans=true)
        @test findall(isnan, ct95.ci_lower) == findall(did_cs.omitted)
        pos = isfinite.(ct90.ci_lower) .& ((ct90.ci_upper .- ct90.ci_lower) .> 0)
        @test any(pos)
        @test all((ct95.ci_upper[pos] .- ct95.ci_lower[pos]) .> (ct90.ci_upper[pos] .- ct90.ci_lower[pos]))

        # EMP-121 & EMP-138: report(; conf_level=0.95) on SUR, 3SLS, EventStudyLP, LPDiDResult
        eqs = [(y, X), (y .+ 0.2 .* randn(rng, 80), X)]
        m_sur = estimate_sur(eqs)
        m_3sls = estimate_3sls(eqs, X)
        for m in (m_sur, m_3sls)
            io_r = IOBuffer()
            report(io_r, m; conf_level=0.95)
            @test occursin("95%", String(take!(io_r)))
        end
        eslp = estimate_did_event_study(mp, :lemp, :first_treat; horizon=2, leads=1, lags=1)
        lpd = estimate_did_lp(mp, :lemp, :first_treat; horizon=2, leads=1)
        for m in (eslp, lpd)
            io_r = IOBuffer()
            report(io_r, m; conf_level=0.95)
            @test occursin("95%", String(take!(io_r)))
        end

        # Remaining Tables.istable registrations (Part 9, 10, 11, 12, IO)
        bea = load_example(:bea_io)
        net = production_network(bea)
        wiot = load_example(:wiot)
        bf_loc = baqaee_farhi(net)
        vc_sv = estimate_vecm(dgp_vecm(rng; T=80).Y, 2; rank=1, varnames=["a", "b", "c"])
        extra_objs = (
            influence_stats(m_ols),
            wild_cluster_bootstrap(m_ols, 2; clusters=repeat(1:10, inner=8), n_boot=30, seed=114),
            _MEM.AndersonRubinCI{Float64}([(0.2, 1.5)], false, false, true, 0.90, 2.7, -2.0, 2.0, 0.3, 1.4, 0.8, 1, :chi2, "x1"),
            select_variables(y, X[:, 2:3]; method=:forward),
            _MEM.OddsRatio{Float64}([1.5], [0.2], [1.1], [2.0], ["x1"], 0.90, "OR", "OR"),
            test_brant(m_ord),
            _MEM.HausmanIIAResult{Float64}(1.2, 0.5, 2, 3),
            _MEM.HansenJTestResult{Float64}(1.0, 0.6, 2, false, "ok"),
            _MEM.HonestDiDResult{Float64}(0.5, [-0.1], [0.5], [0.0], [0.4], 0.3, [0], [0.2], 0.90, :rm, 0.5, :flci),
            _MEM.NegativeWeightResult{Float64}(true, 1, -0.1, [0.6, -0.1, 0.5], [(2004, 2004), (2004, 2005), (2006, 2006)]),
            _MEM.ArellanoBondARTestResult{Float64}(0.5, 0.6, 1),
            _MEM.PVARStability{Float64}([0.5 + 0.0im, 0.3 + 0.0im], [0.5, 0.3], true),
            _MEM.SVECResult{Float64}(Matrix(1.0I, 3, 3), Matrix(1.0I, 3, 3), zeros(3, 3), 2, vc_sv,
                _MEM.IdentificationStatus(:exact, [1, 1, 1], [1, 1, 1], 0), ["s1", "s2", "s3"]),
            _MEM.MCARTestResult{Float64}(2.0, 2, 0.37, 2, [40, 40], zeros(2), Matrix(1.0I, 2, 2), true, 3, 80, 2),
            _MEM.MIWaldTestResult{Float64}(1.5, 2, 20.0, 0.25, 0.1, Matrix(1.0I, 2, 2), zeros(2), 5),
            auto_arima(y[1:40]; max_p=1, max_q=1, max_d=0),
            export_decomposition(wiot),
            hypothetical_extraction(bea, 1),
            io_price_model(bea; dva=ones(size(bea.Z, 1))),
            io_impact(bea, ones(size(bea.Z, 1))),
            io_network_stats(bea),
            vertical_specialization(wiot),
            ras(bea.Z, vec(sum(bea.Z; dims=2)), vec(sum(bea.Z; dims=1))),
            bf_loc,
            bf_loc.elasticities,
            bf_shock_curve(net, 1; n_points=3),
            bf_equilibrium(net; dlogA=zeros(net.n)),
            bf_wedge_decomp(net; dlogA=zeros(net.n)),
            bf_misallocation(net),
            net,
        )
        for obj in extra_objs
            @test Tables.istable(typeof(obj))
            @test nrow(DataFrame(obj)) >= 1
        end
    end
end
