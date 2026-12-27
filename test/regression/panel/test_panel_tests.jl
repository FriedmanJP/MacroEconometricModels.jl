# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, DataFrames, Random, Statistics, LinearAlgebra
using Logging: with_logger

@testset "Panel Specification Tests" begin

    # =========================================================================
    # 1. Hausman Test — X correlated with alpha_i triggers rejection
    # =========================================================================
    @testset "Hausman test" begin
        rng = Random.Xoshiro(1234)
        N_g = 50; T_p = 20; n = N_g * T_p
        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)

        # Entity effects correlated with X (endogeneity for RE)
        alpha = repeat(randn(rng, N_g), inner=T_p)
        x1 = 0.5 .* alpha .+ randn(rng, n)   # correlated with alpha
        x2 = randn(rng, n)
        y = alpha .+ 2.0 .* x1 .- 1.0 .* x2 .+ 0.3 .* randn(rng, n)

        df = DataFrame(id=ids, t=ts, x1=x1, x2=x2, y=y)
        pd = xtset(df, :id, :t)

        fe = estimate_panel_reg(pd, :y, [:x1, :x2]; model=:fe)
        re = estimate_panel_reg(pd, :y, [:x1, :x2]; model=:re)

        # On this finite sample V_FE − V_RE is INDEFINITE. The corrected test reports the
        # (genuinely negative) generalized-inverse statistic with df = rank(dV) < k and does
        # NOT spuriously reject — the old abs()+df=k reported this as a significant rejection.
        tl = Test.TestLogger(respect_maxlog=false)
        ht = with_logger(() -> test_hausman(fe, re), tl)
        @test ht isa PanelTestResult{Float64}
        @test ht.statistic < 0                    # negative form no longer masked by abs()
        @test ht.df == 1                          # rank(dV) < k = 2
        @test ht.pvalue == 1.0                    # never a spurious rejection when chi2 ≤ 0
        @test occursin("non-PSD", ht.description)
        @test any(r -> occursin("not positive semidefinite", r.message), tl.logs)  # warns once

        # Test show method
        io = IOBuffer()
        show(io, ht)
        @test length(String(take!(io))) > 0

        # Error: wrong model types & RP-H7 validation (disjoint regressors / mismatched depvar)
        @test_throws ArgumentError test_hausman(re, fe)
        re_diff = estimate_panel_reg(pd, :y, [:x2]; model=:re)
        fe_only_x1 = estimate_panel_reg(pd, :y, [:x1]; model=:fe)
        @test_throws ArgumentError test_hausman(fe_only_x1, re_diff)
        df_y2 = copy(df); df_y2.y2 = df.y .+ 1.0
        pd_y2 = xtset(df_y2, :id, :t)
        re_y2 = estimate_panel_reg(pd_y2, :y2, [:x1, :x2]; model=:re)
        @test_throws ArgumentError test_hausman(fe, re_y2)

        # RP-H7: test_hausman respects twoway=true on the passed FE model
        fe_tw = estimate_panel_reg(pd, :y, [:x1, :x2]; model=:fe, twoway=true)
        ht_tw = test_hausman(fe_tw, re)
        @test ht_tw isa PanelTestResult{Float64}

        # RP-C1: Unbalanced panel under H0 (exogenous x with E[x]=5, alpha=100) must NOT reject
        rng = Random.Xoshiro(7401)
        ids_u = Int[]; ts_u = Int[]; xu = Float64[]; yu = Float64[]
        for i in 1:120
            Ti = i <= 60 ? 2 : 12
            ai = 100.0 + 2.0 * randn(rng)
            for t in 1:Ti
                xi = 5.0 + randn(rng)
                push!(ids_u, i); push!(ts_u, t); push!(xu, xi); push!(yu, ai + 1.0 * xi + randn(rng))
            end
        end
        pd_u = xtset(DataFrame(id=ids_u, t=ts_u, x=xu, y=yu), :id, :t)
        fe_u = estimate_panel_reg(pd_u, :y, [:x]; model=:fe)
        re_u = estimate_panel_reg(pd_u, :y, [:x]; model=:re)
        ht_u = test_hausman(fe_u, re_u)
        @test ht_u.pvalue > 0.05
    end

    @testset "Hausman generalized-inverse numerics (T085)" begin
        hq = MacroEconometricModels._hausman_quadratic_form
        # (a) full-rank PSD: equals the classical inverse quadratic form, df = k
        chi2, df, nonpsd = hq([1.0, 2.0], [2.0 0.0; 0.0 3.0])
        @test chi2 ≈ (1.0^2 / 2 + 2.0^2 / 3)
        @test df == 2 && nonpsd == false
        A = [1.5 0.4; 0.4 2.2]; b = [0.7, -1.1]
        @test hq(b, A)[1] ≈ dot(b, inv(A) * b)           # generalized inverse == inverse when PD
        # (b) indefinite dV: negative form NOT masked; flagged; df drops to the positive rank
        chi2n, dfn, np = hq([1.0, 1.0], [1.0 0.0; 0.0 -0.5])
        @test chi2n < 0 && np == true && dfn == 1
        # (c) rank-deficient PSD: Moore-Penrose inverse, reduced df, not flagged non-PSD
        chi2r, dfr, npr = hq([1.0, 1.0], [1.0 0.0; 0.0 0.0])
        @test chi2r ≈ 1.0 && dfr == 1 && npr == false
    end

    # =========================================================================
    # 2. Breusch-Pagan LM Test — Large sigma_u triggers rejection
    # =========================================================================
    @testset "Breusch-Pagan LM test" begin
        rng = Random.Xoshiro(2345)
        N_g = 50; T_p = 20; n = N_g * T_p
        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)

        # Large entity effects -> sigma_u^2 >> 0
        alpha = repeat(3.0 .* randn(rng, N_g), inner=T_p)
        x1 = randn(rng, n)
        y = alpha .+ 1.5 .* x1 .+ 0.5 .* randn(rng, n)

        df = DataFrame(id=ids, t=ts, x1=x1, y=y)
        pd = xtset(df, :id, :t)

        re = estimate_panel_reg(pd, :y, [:x1]; model=:re)
        bp = test_breusch_pagan_lm(re)

        @test bp isa PanelTestResult{Float64}
        @test bp.statistic > 0
        @test bp.df == 1
        @test bp.pvalue < 0.05  # should reject: RE needed

        # Error: wrong model type
        fe = estimate_panel_reg(pd, :y, [:x1]; model=:fe)
        @test_throws ArgumentError test_breusch_pagan_lm(fe)

        # RP-H5: Unbalanced Baltagi-Li (1990) denominator calibration under H0 (sigma_u = 0)
        rng = Random.Xoshiro(7402)
        reps = 80
        lms = Float64[]; n_rej = 0
        ids_b = vcat(repeat(1:40, inner=2), repeat(41:80, inner=16))
        ts_b = vcat(repeat(1:2, 40), repeat(1:16, 40))
        nb = length(ids_b)
        for _ in 1:reps
            xb = randn(rng, nb)
            yb = 1.0 .+ 1.5 .* xb .+ randn(rng, nb)
            re_b = estimate_panel_reg(xtset(DataFrame(id=ids_b, t=ts_b, x=xb, y=yb), :id, :t),
                                      :y, [:x]; model=:re)
            bp_b = test_breusch_pagan_lm(re_b)
            push!(lms, bp_b.statistic)
            bp_b.pvalue < 0.05 && (n_rej += 1)
        end
        @test abs(mean(lms) - 1.0) < 0.45
        @test n_rej / reps <= 0.14
    end

    # =========================================================================
    # 3. F-test for FE — Large entity effects triggers rejection
    # =========================================================================
    @testset "F-test for fixed effects" begin
        rng = Random.Xoshiro(3456)
        N_g = 30; T_p = 15; n = N_g * T_p
        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)

        # Large entity effects
        alpha = repeat(5.0 .* randn(rng, N_g), inner=T_p)
        x1 = randn(rng, n)
        x2 = randn(rng, n)
        y = alpha .+ 1.0 .* x1 .- 0.5 .* x2 .+ 0.3 .* randn(rng, n)

        df = DataFrame(id=ids, t=ts, x1=x1, x2=x2, y=y)
        pd = xtset(df, :id, :t)

        fe = estimate_panel_reg(pd, :y, [:x1, :x2]; model=:fe)
        ft = test_fixed_effects(fe)

        @test ft isa PanelTestResult{Float64}
        @test ft.statistic > 0
        @test ft.df == (N_g - 1, n - N_g - 2)
        @test ft.pvalue < 0.05  # should reject: entity effects present

        # Error: wrong model type
        re = estimate_panel_reg(pd, :y, [:x1, :x2]; model=:re)
        @test_throws ArgumentError test_fixed_effects(re)

        # M-4: test_fixed_effects respects twoway=true and omitted collinear columns
        fe_tw = estimate_panel_reg(pd, :y, [:x1, :x2]; model=:fe, twoway=true)
        ft_tw = test_fixed_effects(fe_tw)
        @test ft_tw.df == (fe_tw.hdfe.n_absorbed - 1, dof_residual(fe_tw))
        @test ft_tw.pvalue < 0.05

        df_col = copy(df); df_col.x3 = df.x1 .+ df.x2
        fe_col = estimate_panel_reg(xtset(df_col, :id, :t), :y, [:x1, :x2, :x3]; model=:fe)
        ft_col = test_fixed_effects(fe_col)
        @test ft_col.df == (N_g - 1, n - N_g - 2)
        @test ft_col.statistic ≈ ft.statistic rtol=1e-10
    end

    # =========================================================================
    # 4. Pesaran CD Test — Common shock creates cross-sectional dependence
    # =========================================================================
    @testset "Pesaran CD test" begin
        rng = Random.Xoshiro(4567)
        N_g = 30; T_p = 20; n = N_g * T_p
        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)

        # Common time shock creates cross-sectional dependence
        common_shock = repeat(2.0 .* randn(rng, T_p), N_g)
        alpha = repeat(randn(rng, N_g), inner=T_p)
        x1 = randn(rng, n)
        y = alpha .+ 1.0 .* x1 .+ common_shock .+ 0.3 .* randn(rng, n)

        df = DataFrame(id=ids, t=ts, x1=x1, y=y)
        pd = xtset(df, :id, :t)

        fe = estimate_panel_reg(pd, :y, [:x1]; model=:fe)
        cd = test_pesaran_cd(fe)

        @test cd isa PanelTestResult{Float64}
        @test cd.df == 1
        @test cd.pvalue < 0.05  # should reject: cross-sectional dependence

        # Also works with RE, FD, AB, BB (M-3); rejects :between cleanly
        re = estimate_panel_reg(pd, :y, [:x1]; model=:re)
        cd_re = test_pesaran_cd(re)
        @test cd_re isa PanelTestResult{Float64}
        fd_m = estimate_panel_reg(pd, :y, [:x1]; model=:fd)
        cd_fd = test_pesaran_cd(fd_m)
        @test cd_fd isa PanelTestResult{Float64} && cd_fd.pvalue < 0.05
        be_m = estimate_panel_reg(pd, :y, [:x1]; model=:between, cov_type=:ols)
        @test_throws ArgumentError test_pesaran_cd(be_m)

        # M-5: Tij == 2 degenerate pairs are excluded (requires Tij >= 3)
        df_t2 = DataFrame(id=[1,1, 2,2, 3,3], t=[1,2, 1,2, 1,2],
                          x=[1.0,2.0, 1.5,0.5, -1.0,0.5], y=[1.1,2.3, 1.4,0.8, -0.8,0.2])
        fe_t2 = estimate_panel_reg(xtset(df_t2, :id, :t), :y, [:x]; model=:fe)
        @test_throws ArgumentError test_pesaran_cd(fe_t2)
    end

    # =========================================================================
    # 5. Wooldridge AR Test — AR(1) errors trigger serial correlation
    # =========================================================================
    @testset "Wooldridge AR(1) test" begin
        rng = Random.Xoshiro(5678)
        N_g = 50; T_p = 25; n = N_g * T_p
        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)

        alpha = repeat(randn(rng, N_g), inner=T_p)
        x1 = randn(rng, n)

        # Generate AR(1) errors with rho=0.7
        e = zeros(n)
        ar_rho = 0.7
        for g in 1:N_g
            offset = (g - 1) * T_p
            e[offset + 1] = randn(rng)
            for t in 2:T_p
                e[offset + t] = ar_rho * e[offset + t - 1] + randn(rng)
            end
        end
        y = alpha .+ 1.5 .* x1 .+ e

        df = DataFrame(id=ids, t=ts, x1=x1, y=y)
        pd = xtset(df, :id, :t)

        fe = estimate_panel_reg(pd, :y, [:x1]; model=:fe)
        wt = test_wooldridge_ar(fe)

        @test wt isa PanelTestResult{Float64}
        @test wt.statistic > 0
        @test wt.df == (1, N_g - 1)
        @test wt.pvalue < 0.05  # should reject: serial correlation present

        # Error: wrong model type
        re = estimate_panel_reg(pd, :y, [:x1]; model=:re)
        @test_throws ArgumentError test_wooldridge_ar(re)

        # RP-H6: Calendar-gap awareness — gapped pure i.i.d. panel (t in [1,2,5,6]) must NOT reject!
        rng = Random.Xoshiro(7403)
        Ng_g = 120; t_gap = [1, 2, 5, 6]; ng = Ng_g * length(t_gap)
        ids_g = repeat(1:Ng_g, inner=length(t_gap))
        ts_g = repeat(t_gap, Ng_g)
        xg = randn(rng, ng)
        yg = repeat(randn(rng, Ng_g), inner=length(t_gap)) .+ 1.5 .* xg .+ randn(rng, ng)
        fe_g = estimate_panel_reg(xtset(DataFrame(id=ids_g, t=ts_g, x=xg, y=yg), :id, :t),
                                  :y, [:x]; model=:fe)
        # No consecutive pairs of consecutive differences exist in [1,2,5,6] (diffs at t=2 and t=6, gap=4)
        @test_throws ArgumentError test_wooldridge_ar(fe_g)

        # With consecutive diffs separated by a gap (t in [1,2,3, 7,8,9]), pairs (2,3) and (8,9)
        # are valid while (3,8) is NOT paired across the gap -> pure i.i.d. does NOT reject
        t_gap2 = [1, 2, 3, 7, 8, 9]; ng2 = Ng_g * length(t_gap2)
        ids_g2 = repeat(1:Ng_g, inner=length(t_gap2))
        ts_g2 = repeat(t_gap2, Ng_g)
        xg2 = randn(rng, ng2)
        yg2 = repeat(randn(rng, Ng_g), inner=length(t_gap2)) .+ 1.5 .* xg2 .+ randn(rng, ng2)
        fe_g2 = estimate_panel_reg(xtset(DataFrame(id=ids_g2, t=ts_g2, x=xg2, y=yg2), :id, :t),
                                   :y, [:x]; model=:fe)
        wt_g2 = test_wooldridge_ar(fe_g2)
        @test wt_g2.pvalue > 0.05
    end

    # =========================================================================
    # 6. Modified Wald Test — Heterogeneous sigma_i triggers rejection
    # =========================================================================
    @testset "Modified Wald test" begin
        rng = Random.Xoshiro(6789)
        N_g = 40; T_p = 20; n = N_g * T_p
        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)

        alpha = repeat(randn(rng, N_g), inner=T_p)
        x1 = randn(rng, n)

        # Heterogeneous error variance across groups
        sigma_vec = repeat(0.5 .+ 3.0 .* rand(rng, N_g), inner=T_p)
        e = sigma_vec .* randn(rng, n)
        y = alpha .+ 2.0 .* x1 .+ e

        df = DataFrame(id=ids, t=ts, x1=x1, y=y)
        pd = xtset(df, :id, :t)

        fe = estimate_panel_reg(pd, :y, [:x1]; model=:fe)
        mw = test_modified_wald(fe)

        @test mw isa PanelTestResult{Float64}
        @test mw.statistic > 0
        @test mw.df == N_g - 1
        @test mw.pvalue < 0.05  # should reject: groupwise heteroskedasticity

        # Error: wrong model type
        re = estimate_panel_reg(pd, :y, [:x1]; model=:re)
        @test_throws ArgumentError test_modified_wald(re)

        # RP-H4: Greene 4th-moment V_i handles homoskedastic heavy-tailed t_5 errors without blowup
        rng = Random.Xoshiro(7404)
        Ng_t, Tp_t = 50, 30; nt = Ng_t * Tp_t
        ids_t = repeat(1:Ng_t, inner=Tp_t); ts_t = repeat(1:Tp_t, Ng_t)
        xt = randn(rng, nt)
        # Student-t(5) via normal / sqrt(chi2(5)/5) (zero extra Distribution RNG calls)
        z_t = randn(rng, nt)
        chi2_5 = [sum(abs2, randn(rng, 5)) for _ in 1:nt]
        et = z_t ./ sqrt.(chi2_5 ./ 5.0)
        yt = repeat(randn(rng, Ng_t), inner=Tp_t) .+ 1.5 .* xt .+ et
        fe_t = estimate_panel_reg(xtset(DataFrame(id=ids_t, t=ts_t, x=xt, y=yt), :id, :t),
                                  :y, [:x]; model=:fe)
        mw_t = test_modified_wald(fe_t)
        @test mw_t.df == Ng_t - 1
        @test mw_t.pvalue > 0.01

        # EMP-130: N == 1 throws ArgumentError; N == 3 has df == 2; MC size at N=40, T=5 calibrated
        pd_n1 = xtset(DataFrame(id=ones(Int, 10), t=1:10, x=randn(rng, 10), y=randn(rng, 10)), :id, :t)
        fe_n1 = estimate_panel_reg(pd_n1, :y, [:x]; model=:fe, cov_type=:ols)
        @test_throws ArgumentError test_modified_wald(fe_n1)

        pd_n3 = xtset(DataFrame(id=repeat(1:3, inner=40), t=repeat(1:40, 3),
                                x=randn(rng, 120), y=randn(rng, 120)), :id, :t)
        @test test_modified_wald(estimate_panel_reg(pd_n3, :y, [:x]; model=:fe)).df == 2

        rng = Random.Xoshiro(1101)
        R_mc = 200
        rej5 = 0
        ws5 = Vector{Float64}(undef, R_mc)
        ids_mc = repeat(1:40, inner=5)
        ts_mc = repeat(1:5, 40)
        for r in 1:R_mc
            xm = randn(rng, 200)
            ym = repeat(randn(rng, 40), inner=5) .+ xm .+ randn(rng, 200)
            fem = estimate_panel_reg(xtset(DataFrame(id=ids_mc, t=ts_mc, x=xm, y=ym), :id, :t),
                                     :y, [:x]; model=:fe)
            mwr = test_modified_wald(fem)
            ws5[r] = mwr.statistic
            rej5 += mwr.pvalue < 0.05
        end
        @test rej5 / R_mc <= 0.08
        @test abs(mean(ws5) - 39.0) < 3.0

        # Non-degenerate nominal size at T=20 and clear hetero power at T=5
        rng = Random.Xoshiro(1102)
        rej20 = 0
        ids20 = repeat(1:40, inner=20)
        ts20 = repeat(1:20, 40)
        for _ in 1:R_mc
            xm = randn(rng, 800)
            ym = repeat(randn(rng, 40), inner=20) .+ xm .+ randn(rng, 800)
            fem = estimate_panel_reg(xtset(DataFrame(id=ids20, t=ts20, x=xm, y=ym), :id, :t),
                                     :y, [:x]; model=:fe)
            rej20 += test_modified_wald(fem).pvalue < 0.05
        end
        @test 0.015 <= rej20 / R_mc <= 0.11

        rng = Random.Xoshiro(1103)
        R_pow = 50
        rej_pow = 0
        sig_het = repeat(range(0.5, 2.0; length=40), inner=5)
        for _ in 1:R_pow
            xm = randn(rng, 200)
            ym = repeat(randn(rng, 40), inner=5) .+ xm .+ sig_het .* randn(rng, 200)
            fem = estimate_panel_reg(xtset(DataFrame(id=ids_mc, t=ts_mc, x=xm, y=ym), :id, :t),
                                     :y, [:x]; model=:fe)
            rej_pow += test_modified_wald(fem).pvalue < 0.05
        end
        @test rej_pow / R_pow > 0.40
    end

    # =========================================================================
    # Non-rejection cases (sanity checks)
    # =========================================================================
    @testset "Non-rejection under null" begin
        rng = Random.Xoshiro(9999)
        N_g = 30; T_p = 20; n = N_g * T_p
        ids = repeat(1:N_g, inner=T_p)
        ts = repeat(1:T_p, N_g)

        # No entity effects, no serial correlation, homoskedastic, no CSD
        x1 = randn(rng, n)
        y = 1.0 .+ 2.0 .* x1 .+ 0.5 .* randn(rng, n)

        df = DataFrame(id=ids, t=ts, x1=x1, y=y)
        pd = xtset(df, :id, :t)

        fe = estimate_panel_reg(pd, :y, [:x1]; model=:fe)
        re = estimate_panel_reg(pd, :y, [:x1]; model=:re)

        # Hausman: should NOT reject (RE is consistent when no correlation)
        ht = test_hausman(fe, re)
        @test ht.pvalue > 0.01

        # F-test FE: no entity effects -> should generally NOT reject
        ft = test_fixed_effects(fe)
        @test ft.pvalue > 0.01

        # Pesaran CD: iid errors -> should NOT reject
        cd = test_pesaran_cd(fe)
        @test cd.pvalue > 0.01
    end

    @testset "xtprobit validation" begin
        df = DataFrame(id=repeat(1:10, inner=4), t=repeat(1:4, 10),
                       x=randn(Random.Xoshiro(1429), 40),
                       y=Float64.(rand(Random.Xoshiro(1430), 40) .< 0.5))
        pd = xtset(df, :id, :t)
        @test_throws ArgumentError estimate_panel_probit(pd, :y, [:x]; model=:fe)
        @test_throws ArgumentError estimate_panel_probit(pd, :missing, [:x])
        @test_throws ArgumentError estimate_panel_probit(pd, :y, [:nope])
        df.y[1] = 2.0
        pd2 = xtset(df, :id, :t)
        @test_throws ArgumentError estimate_panel_probit(pd2, :y, [:x])
    end
end
