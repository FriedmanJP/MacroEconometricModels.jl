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

const _MEM224 = MacroEconometricModels

@testset "Reporting & Tables v2.2.4 (#1181, #1182, #1183, #1184)" begin

    # ── #1181: Degeneracy semantics, omitted column, zero-SE guards & _diag_se ──
    @testset "#1181: _coef_nt_simple & omitted column alignment" begin
        # Direct zero / negative / non-finite SE and omitted-row contract
        names_t = ["a", "b", "c", "d", "e", "f"]
        est_t = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        se_t = [0.0, -0.5, NaN, Inf, 0.25, 0.5]
        om_t = [false, false, false, false, true, false]
        nt = _MEM224._coef_nt_simple(names_t, est_t, se_t, :t, 20; level=0.95, omitted=om_t)
        @test nt.omitted == om_t
        for i in 1:5
            @test isnan(nt.std_error[i])
            @test isnan(nt.stat[i])
            @test isnan(nt.p_value[i])
            @test isnan(nt.ci_lower[i])
            @test isnan(nt.ci_upper[i])
        end
        # Row 6 exact analytical t-distribution values
        t_crit = quantile(TDist(20), 0.975)
        @test nt.std_error[6] ≈ 0.5 atol=1e-12
        @test nt.stat[6] ≈ 12.0 atol=1e-12
        @test nt.p_value[6] ≈ 2 * (1 - cdf(TDist(20), 12.0)) atol=1e-12
        @test nt.ci_lower[6] ≈ 6.0 - t_crit * 0.5 atol=1e-12
        @test nt.ci_upper[6] ≈ 6.0 + t_crit * 0.5 atol=1e-12

        # Non-finite estimate also yields NaN stat/p/CI
        nt_nf = _MEM224._coef_nt_simple(["x"], [NaN], [0.5], :z, 0; level=0.90)
        @test isnan(nt_nf.stat[1])
        @test isnan(nt_nf.p_value[1])
        @test isnan(nt_nf.ci_lower[1])
        @test isnan(nt_nf.ci_upper[1])

        # Mismatched omitted mask length fails closed
        @test_throws ArgumentError _MEM224._coef_nt_simple(["x", "y"], [1.0, 2.0], [0.5, 0.5], :z, 0;
                                                           omitted=[true])

        # RegModel near-singular design under collinearity=:omit
        rng = Xoshiro(11811)
        n = 60
        x1 = randn(rng, n)
        x2 = 2.0 .* x1 .+ 1e-8
        y = 1.0 .+ 3.0 .* x1 .+ 0.2 .* randn(rng, n)
        m_reg = estimate_reg(y, hcat(ones(n), x1, x2);
                             varnames=["const", "x1", "x2"], collinearity=:omit)
        df_reg = DataFrame(m_reg)
        @test "omitted" in names(df_reg)
        @test Tables.schema(m_reg) == Tables.schema(Tables.columns(m_reg))
        @test df_reg.omitted == [false, false, true]
        @test isnan(df_reg.std_error[3])
        @test isnan(df_reg.stat[3])
        @test isnan(df_reg.p_value[3])
        @test isnan(df_reg.ci_lower[3])
        @test isnan(df_reg.ci_upper[3])
        @test all(isfinite, df_reg.std_error[1:2])
        @test all(isfinite, df_reg.ci_lower[1:2])

        # PanelRegModel exposes omitted column
        n_u, t_u = 10, 8
        ids = repeat(1:n_u, inner=t_u)
        ts = repeat(1:t_u, n_u)
        xp1 = randn(rng, n_u * t_u)
        xp2 = 2.0 .* xp1
        yp = 1.5 .* xp1 .+ 0.3 .* randn(rng, n_u * t_u)
        pd = xtset(DataFrame(id=ids, t=ts, y=yp, x1=xp1, x2=xp2), :id, :t)
        m_pan = estimate_panel_reg(pd, :y, [:x1, :x2]; model=:fe, collinearity=:omit)
        df_pan = DataFrame(m_pan)
        @test "omitted" in names(df_pan)
        @test Tables.schema(m_pan) == Tables.schema(Tables.columns(m_pan))
        @test df_pan.omitted == [false, true]
        @test isnan(df_pan.std_error[2])
        @test isnan(df_pan.ci_lower[2])
        @test isnan(df_pan.ci_upper[2])

        # ARDLModel exposes omitted column
        t_a = 80
        xa = randn(rng, t_a)
        ya = zeros(t_a)
        for t in 2:t_a
            ya[t] = 0.4 * ya[t - 1] + 0.8 * xa[t] + 0.2 * randn(rng)
        end
        m_ardl = estimate_ardl(ya, reshape(xa, :, 1); p=1, q=[1], xnames=["x1"])
        df_ardl = DataFrame(m_ardl)
        @test "omitted" in names(df_ardl)
        @test df_ardl.omitted isa AbstractVector{Bool}
        @test length(df_ardl.omitted) == nrow(df_ardl)
        @test all(.!df_ardl.omitted)

        # ARDLModel with omitted column: DataFrame CIs match confint(m_ardl_om) exactly
        xa2 = 2.0 .* xa .+ 1e-8 .* randn(rng, t_a)
        m_ardl_om = @test_logs (:warn, r"Collinearity detected") match_mode=:any estimate_ardl(
            ya, hcat(xa, xa2); p=1, q=[1, 1], xnames=["x1", "x2"], collinearity=:omit)
        @test any(m_ardl_om.omitted)
        ci_ardl = confint(m_ardl_om)
        df_ardl_om = DataFrame(m_ardl_om)
        kept_ardl = findall(.!m_ardl_om.omitted)
        @test isapprox(df_ardl_om.ci_lower[kept_ardl], ci_ardl[kept_ardl, 1]; atol=1e-10)
        @test isapprox(df_ardl_om.ci_upper[kept_ardl], ci_ardl[kept_ardl, 2]; atol=1e-10)
        @test all(isnan, df_ardl_om.std_error[m_ardl_om.omitted])

        # MarginalEffects & OddsRatio zero-SE guards (at stored and rescaled levels)
        me_zero = MarginalEffects{Float64}(
            [0.25, 0.50], [0.0, 0.10], [0.0, 5.0], [1.0, 1e-6],
            [0.25, 0.33], [0.25, 0.67], ["x1", "x2"], :ame, 0.90)
        for lv in (0.90, 0.95)
            df_mz = DataFrame(_MEM224._coef_nt(me_zero; level=lv))
            @test df_mz.estimate[1] == 0.25
            @test isnan(df_mz.std_error[1])
            @test isnan(df_mz.stat[1])
            @test isnan(df_mz.p_value[1])
            @test isnan(df_mz.ci_lower[1])
            @test isnan(df_mz.ci_upper[1])
            @test isfinite(df_mz.std_error[2])
        end
        or_zero = OddsRatio{Float64}(
            [1.0, NaN, 2.0], [0.0, NaN, 0.4], [1.0, NaN, 1.4], [1.0, NaN, 2.8],
            ["x1", "x2", "x3"], 0.90, "Odds Ratios", "Odds Ratio")
        df_oz = DataFrame(or_zero)
        @test df_oz.ratio[1] == 1.0
        @test isnan(df_oz.std_error[1])
        @test isnan(df_oz.ci_lower[1])
        @test isnan(df_oz.ci_upper[1])
        @test isnan(df_oz.ratio[2])
        @test isnan(df_oz.std_error[2])
        @test isnan(df_oz.ci_lower[2])
        @test isnan(df_oz.ci_upper[2])
        @test all(isnan, confint(or_zero; level=0.95)[1, :])
        @test all(isnan, confint(or_zero; level=0.95)[2, :])
        @test isfinite(df_oz.std_error[3])

        # _diag_se in reporting & plotting delegates to _safe_diag_se
        V_neg = [4.0 0.0 0.0; 0.0 -1e-16 0.0; 0.0 0.0 -0.05]
        se_rep = _MEM224._diag_se(V_neg, 3)
        se_plt = _MEM224._diag_se(V_neg)
        @test se_rep[1] ≈ 2.0 atol=1e-12
        @test se_rep[2] ≈ 0.0 atol=1e-12
        @test isnan(se_rep[3])
        @test se_plt[1] ≈ 2.0 atol=1e-12
        @test se_plt[2] ≈ 0.0 atol=1e-12
        @test isnan(se_plt[3])
    end

    @testset "#1181: EventStudyLP & LPDiDResult zero-SE guards" begin
        pd_mini = xtset(DataFrame(
            id=repeat(1:4, inner=4), t=repeat(1:4, 4),
            y=collect(1.0:16.0), d=vcat(zeros(Int, 8), fill(3, 8)),
        ), :id, :t)
        et = [-2, -1, 0, 1]
        co = [0.2, 0.0, 1.0, 1.5]
        se = [0.3, 0.0, 0.4, 0.5]
        es = _MEM224.EventStudyLP{Float64}(
            co, se, co .- 0.5, co .+ 0.5, et, -1,
            Matrix{Float64}[], Matrix{Float64}[], Matrix{Float64}[], Int[],
            "y", "d", 16, 4, 1, 1, 1, false, :unit, 0.90, pd_mini,
        )
        for lv in (0.90, 0.95)
            ct = coef_table(es; conf_level=lv)
            @test isnan(ct.std_error[2])
            @test isnan(ct.stat[2])
            @test isnan(ct.p_value[2])
            @test isnan(ct.ci_lower[2])
            @test isnan(ct.ci_upper[2])
            @test isfinite(ct.stat[3]) && isfinite(ct.ci_lower[3]) && isfinite(ct.ci_upper[3])
        end

        lpd = _MEM224.LPDiDResult{Float64}(
            co, se, co .- 0.5, co .+ 0.5, et, -1, fill(10, 4),
            (coef=1.2, se=0.0, ci_lower=1.2, ci_upper=1.2, nobs=20),
            (coef=0.1, se=0.2, ci_lower=-0.2, ci_upper=0.4, nobs=15),
            Matrix{Float64}[], "y", "d", 16, 4, :absorbing, nothing,
            false, false, 1, 0, 1, 1, :unit, 0.90, pd_mini,
        )
        for lv in (0.90, 0.95)
            ct_lp = coef_table(lpd; conf_level=lv)
            # Dynamic ref row (idx 2) and zero-SE Post-pooled row (idx 6) must be NaN
            for idx in (2, 6)
                @test isnan(ct_lp.std_error[idx])
                @test isnan(ct_lp.stat[idx])
                @test isnan(ct_lp.p_value[idx])
                @test isnan(ct_lp.ci_lower[idx])
                @test isnan(ct_lp.ci_upper[idx])
            end
            @test isfinite(ct_lp.stat[5]) && isfinite(ct_lp.ci_upper[5])
        end
    end

    # ── #1182: Unit-root p_values & metadata() on live test results ────────────
    @testset "#1182: NgPerron, DFGLS & HEGY live p-values and metadata()" begin
        rng = Xoshiro(11821)
        y_st = randn(rng, 160)
        ng = test_ng_perron(y_st; trend=:constant)
        df_ng = DataFrame(ng)
        @test nrow(df_ng) == 4
        p_ng = _MEM224._ng_perron_pvalues(ng)
        for i in 1:4
            @test !ismissing(df_ng.p_value[i])
            @test isfinite(df_ng.p_value[i]) && 0.0 <= df_ng.p_value[i] <= 1.0
            @test df_ng.p_value[i] ≈ p_ng[i] atol=1e-12
            @test (df_ng.statistic[i] < df_ng.cv_5pct[i]) == (df_ng.p_value[i] < 0.05)
        end

        dg = test_dfgls(y_st; trend=:constant)
        df_dg = DataFrame(dg)
        @test nrow(df_dg) == 6
        p_dm = _MEM224._dfgls_m_pvalues(dg)
        for i in 1:4
            row = i + 2
            @test !ismissing(df_dg.p_value[row])
            @test isfinite(df_dg.p_value[row]) && 0.0 <= df_dg.p_value[row] <= 1.0
            @test df_dg.p_value[row] ≈ p_dm[i] atol=1e-12
            @test (df_dg.statistic[row] < df_dg.cv_5pct[row]) == (df_dg.p_value[row] < 0.05)
        end

        y_q = randn(rng, 120)
        he = test_hegy(y_q; frequency=4, trend=:constant)
        df_he = DataFrame(he)
        p_he = _MEM224._hegy_pvalues(he)
        @test length(p_he) == nrow(df_he)
        for i in 1:2
            @test !ismissing(df_he.p_value[i]) && isfinite(df_he.p_value[i])
            @test (df_he.statistic[i] < df_he.cv_5pct[i]) == (df_he.p_value[i] < 0.05)
        end
        for i in 3:(2 + length(he.pair_F))
            @test !ismissing(df_he.p_value[i]) && isfinite(df_he.p_value[i])
            @test (df_he.statistic[i] > df_he.cv_5pct[i]) == (df_he.p_value[i] < 0.05)
        end
        @test ismissing(df_he.p_value[end - 1])
        @test ismissing(df_he.p_value[end])

        # metadata(r) carries required test specification keys
        for r in (test_adf(y_st), test_kpss(y_st), test_pp(y_st), ng, dg, he)
            md = metadata(r)
            for k in (:h0, :h1, :cv_source, :pvalue_method, :tail, :nobs, :reference)
                @test haskey(md, k)
            end
        end
    end

    # ── #1183: Universal report(io, m; conf_level=0.95) contract sweep ─────────
    @testset "#1183: report(; conf_level=...) contract sweep across models" begin
        rng = Xoshiro(11831)
        n = 100
        y = randn(rng, n)
        X1 = randn(rng, n, 2)
        X = hcat(ones(n), X1)
        y_reg = X * [1.0, 0.5, -0.4] .+ 0.3 .* randn(rng, n)
        y_bin = Float64.(y_reg .> median(y_reg))
        y_ord = [v < -0.5 ? 1 : (v < 0.5 ? 2 : 3) for v in y_reg]
        y_cnt = Float64.(max.(round.(Int, exp.(0.2 .* X1[:, 1] .+ 0.5)), 0))
        y_pos = max.(y_reg, 0.0)
        Y2 = randn(rng, n, 2)
        Y3 = randn(rng, n, 3)

        # Panel data
        n_u, t_u = 12, 10
        ids = repeat(1:n_u, inner=t_u)
        ts = repeat(1:t_u, n_u)
        x_p1 = randn(rng, n_u * t_u)
        x_p2 = randn(rng, n_u * t_u)
        y_p = 0.5 .* x_p1 .- 0.3 .* x_p2 .+ 0.4 .* randn(rng, n_u * t_u)
        z_p = x_p1 .+ 0.5 .* randn(rng, n_u * t_u)
        pd = xtset(DataFrame(id=ids, t=ts, y=y_p, x1=x_p1, x2=x_p2, z=z_p,
                             yb=Float64.(y_p .> 0.0)), :id, :t)

        # Cointegration series
        x_rw = cumsum(randn(rng, 80))
        y_coint = 1.0 .+ 2.0 .* x_rw .+ 0.3 .* randn(rng, 80)

        # Panel cointegration
        xc_p = reduce(vcat, [cumsum(randn(rng, 15)) for _ in 1:6])
        yc_p = 1.5 .* xc_p .+ 0.3 .* randn(rng, 90)
        pd_c = xtset(DataFrame(id=repeat(1:6, inner=15), t=repeat(1:15, 6), y=yc_p, x=xc_p), :id, :t)

        # MIDAS data
        t_m, m_f, k_hf = 80, 3, 6
        x_hf = randn(rng, t_m * m_f + k_hf)
        y_mid = [1.0 + 0.5 * x_hf[t * m_f + k_hf] + 0.2 * randn(rng) for t in 1:t_m]

        # Volatility & MGARCH series
        y_vol = zeros(200)
        h_v = ones(200)
        for t in 2:200
            h_v[t] = 0.08 + 0.12 * y_vol[t - 1]^2 + 0.78 * h_v[t - 1]
            y_vol[t] = sqrt(h_v[t]) * randn(rng)
        end
        Y_mg = hcat(y_vol[1:120], 0.4 .* y_vol[1:120] .+ 0.8 .* randn(rng, 120))

        # DiD data
        mp = load_example(:mpdta)
        did_cs = estimate_did(mp, :lemp, :first_treat; method=:callaway_santanna,
                              leads=1, horizon=2, n_boot=80, conf_level=0.90, seed=1183)
        eslp = estimate_did_event_study(mp, :lemp, :first_treat; horizon=2, leads=1, lags=1)
        lpd = estimate_did_lp(mp, :lemp, :first_treat; horizon=2, leads=1)

        # ARDL & long-run
        x_a = randn(rng, 90)
        y_a = zeros(90)
        for t in 2:90
            y_a[t] = 0.5 * y_a[t - 1] + 0.6 * x_a[t] + 0.2 * randn(rng)
        end
        m_ardl = estimate_ardl(y_a, reshape(x_a, :, 1); p=1, q=[1], xnames=["x1"])
        lr_ardl = _MEM224.ARDLLongRun{Float64}([1.2], [0.25], 0.5, ["x1"])

        # Nonlinear TS (compact)
        gnp = load_example(:gnp_hamilton).data[:, 1]
        m_ms = estimate_ms_ar(gnp, 1; k_regimes=2, max_iter=100)
        m_star = estimate_star(gnp, 1; d=1, max_iter=60)

        # Panel VAR
        pd_pv = xtset(DataFrame(id=repeat(1:10, inner=15), t=repeat(1:15, 10),
                                y1=randn(rng, 150), y2=randn(rng, 150)), :id, :t)
        m_pvar = estimate_pvar(pd_pv, 1)

        # Factor & FAVAR
        X_fac = randn(rng, 80, 6)
        m_fac = estimate_factors(X_fac, 2)
        m_favar = estimate_favar(X_fac, 1:2, 1, 1)
        m_ar = estimate_ar(y, 1)
        m_garch = estimate_garch(y_vol, 1, 1)
        m_coint = estimate_cointreg(y_coint, reshape(x_rw, :, 1); method=:fmols)
        m_bvar = let rng = Xoshiro(11832)
            estimate_bvar(Y2, 1; n_draws=30, rng=rng)
        end

        # Models whose report(io, m; conf_level=...) MUST print "95%" and differ from 68%
        ci_models = (
            estimate_reg(y_reg, X),
            estimate_logit(y_bin, X),
            estimate_probit(y_bin, X),
            estimate_ologit(y_ord, X1),
            estimate_oprobit(y_ord, X1),
            estimate_mlogit(y_ord, X),
            estimate_poisson(y_cnt, X),
            estimate_negbin(y_cnt, X),
            estimate_tobit(y_pos, X),
            estimate_robust(y_reg, X),
            estimate_qreg(y_reg, X, [0.5]),
            estimate_rdd(y_reg, X1[:, 1]; cutoff=0.0),
            estimate_panel_reg(pd, :y, [:x1, :x2]; model=:fe),
            estimate_panel_iv(pd, :y, [:x1], [:x2], [:z]; model=:fe),
            estimate_panel_logit(pd, :yb, [:x1, :x2]),
            estimate_panel_probit(pd, :yb, [:x1, :x2]),
            estimate_sur([(y_reg, X), (y_reg .+ 0.2 .* randn(rng, n), X)]),
            estimate_3sls([(y_reg, X), (y_reg .+ 0.2 .* randn(rng, n), X)], X),
            estimate_var(Y2, 1),
            m_bvar,
            did_cs,
            eslp,
            lpd,
            m_ar,
            estimate_arma(y, 1, 1),
            estimate_arima(y, 1, 0, 1),
            m_garch,
            estimate_egarch(y_vol, 1, 1),
            estimate_dcc(Y_mg),
            m_coint,
            estimate_panel_cointreg(pd_c, :y, [:x]; method=:fmols),
            m_ardl,
            lr_ardl,
            estimate_midas(y_mid, x_hf[(k_hf + 1):end]; m=m_f, K=k_hf, weights=:expalmon),
            m_ms,
            m_star,
            m_pvar,
            m_favar,
        )

        for m in ci_models
            s95 = sprint(io -> report(io, m; conf_level=0.95))
            s68 = sprint(io -> report(io, m; conf_level=0.68))
            @test occursin("95%", s95) || (occursin("2.5%", s95) && occursin("97.5%", s95))
            @test s95 != s68
        end

        # Specific exact CI bound spot-checks for newly wired #1183 types
        for m in (m_ar, m_garch, m_coint, m_ardl, lr_ardl, m_pvar, m_favar)
            ci95 = confint(m; level=0.95)
            s95 = sprint(io -> report(io, m; conf_level=0.95))
            idx_f = findfirst(i -> isfinite(ci95[i, 1]) && isfinite(ci95[i, 2]) && ci95[i, 1] < ci95[i, 2],
                              axes(ci95, 1))
            @test idx_f !== nothing
            @test occursin(_MEM224._fmt(ci95[idx_f, 1]), s95)
            @test occursin(_MEM224._fmt(ci95[idx_f, 2]), s95)
        end

        # AbstractFactorModel accepts conf_level without error
        @test !isempty(sprint(io -> report(io, m_fac; conf_level=0.95)))
    end

    # ── #1184: DIDResult band columns, DIDAggResult & QuantileImpulseResponse ──
    @testset "#1184: DIDResult, DIDAggResult & QuantileImpulseResponse columns" begin
        mp = load_example(:mpdta)
        did_u = estimate_did(mp, :lemp, :first_treat; method=:callaway_santanna,
                             cband=true, conf_level=0.90, n_boot=120, seed=11841)
        did_p = estimate_did(mp, :lemp, :first_treat; method=:callaway_santanna,
                             cband=false, conf_level=0.90, n_boot=120, seed=11841)

        df_u = DataFrame(did_u)
        df_p = DataFrame(did_p)
        for col in ("omitted", "band_type", "crit_value", "conf_level")
            @test col in names(df_u)
            @test col in names(df_p)
        end
        @test Tables.schema(did_u) == Tables.schema(Tables.columns(did_u))
        @test all(==( :uniform ), df_u.band_type)
        @test all(==( :pointwise ), df_p.band_type)
        @test all(df_u.crit_value .≈ Float64(did_u.crit_value))
        @test all(df_p.crit_value .≈ Float64(did_p.crit_value))
        @test all(df_u.conf_level .≈ 0.90)
        @test all(df_p.conf_level .≈ 0.90)

        # Rescaled coef_table updates crit_value and conf_level consistently
        ct_p95 = coef_table(did_p; conf_level=0.95)
        @test all(ct_p95.conf_level .≈ 0.95)
        @test all(isapprox.(ct_p95.crit_value, quantile(Normal(), 0.975); atol=1e-10))

        # Show / report disclose band type cleanly
        s_u = sprint(io -> report(io, did_u))
        s_p = sprint(io -> report(io, did_p))
        @test occursin("Simultaneous", s_u)
        @test occursin("Pointwise", s_p)

        # DIDAggResult across all 4 aggregations
        for tp in (:simple, :group, :calendar, :dynamic)
            ag = aggte(did_u; type=tp, cband=true, conf_level=0.90, n_boot=120, seed=11842)
            @test Tables.istable(typeof(ag))
            df_ag = DataFrame(ag)
            for col in ("type", "coord", "term", "estimate", "std_error", "stat",
                        "p_value", "ci_lower", "ci_upper", "band_type", "crit_value", "conf_level")
                @test col in names(df_ag)
            end
            @test all(==(tp), df_ag.type)
            if tp === :simple
                @test nrow(df_ag) == 1
                @test df_ag.estimate[1] ≈ ag.overall_att atol=1e-12
                @test df_ag.std_error[1] ≈ ag.overall_se atol=1e-12
                @test df_ag.ci_lower[1] ≈ ag.overall_ci_lower atol=1e-12
                @test df_ag.ci_upper[1] ≈ ag.overall_ci_upper atol=1e-12
            else
                @test nrow(df_ag) == length(ag.att)
                @test isapprox(df_ag.estimate, Float64.(ag.att); atol=1e-12, nans=true)
                @test isapprox(df_ag.ci_lower, Float64.(ag.ci_lower); atol=1e-12, nans=true)
                @test isapprox(df_ag.ci_upper, Float64.(ag.ci_upper); atol=1e-12, nans=true)
            end
            s_ag = sprint(io -> report(io, ag; conf_level=0.95))
            @test occursin("95%", s_ag)
            @test occursin("Band type", s_ag)
        end

        # QuantileImpulseResponse preserves ci_type & conf_level
        rng = Xoshiro(11843)
        qv = estimate_qvar(randn(rng, 80, 2), 1, [0.25, 0.75]; cov_type=:asymptotic)
        qir = irf(qv, 4; ci_method=:none, conf_level=0.80)
        lt_q = long_table(qir)
        df_q = DataFrame(qir)
        for d in (lt_q, df_q)
            @test "ci_type" in names(d)
            @test "conf_level" in names(d)
            @test all(==(qir.ci_type), d.ci_type)
            @test all(d.conf_level .≈ Float64(qir.conf_level))
        end
    end
end
