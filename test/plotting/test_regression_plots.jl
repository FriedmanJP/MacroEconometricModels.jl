# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, Random, DataFrames, LinearAlgebra, Distributions, MacroEconometricModels
isdefined(@__MODULE__, :check_plot) || include(joinpath(@__DIR__, "plot_test_helpers.jl"))

const _MEM = MacroEconometricModels

function _check_reg_svg(p::PlotOutput; expect_single::Bool=false)
    check_plot(p); assert_all_json_valid(p)
    if expect_single
        m_ft = match(r"<div class=\"figure-title\">([^<]+)</div>", p.html)
        if m_ft !== nothing
            @test !occursin("<div class=\"panel-title\">$(m_ft.captures[1])</div>", p.html)
        end
    end
    svg = render_svg(p)
    @test startswith(svg, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>")
    @test occursin("xmlns=\"http://www.w3.org/2000/svg\"", svg)
    @test !occursin("var(--mem-", svg) && !occursin("<script", svg) && !occursin("NaN", svg)
    return svg
end

# Small panels / cross-sections for the micro coefficient plots.
function _laneD_panel(; N=8, Tt=10, varnames=("x1", "x2"), seed=11)
    rng = Xoshiro(seed)
    df = DataFrame(id=repeat(1:N, inner=Tt), time=repeat(1:Tt, outer=N))
    df[!, varnames[1]] = randn(rng, N * Tt)
    df[!, varnames[2]] = randn(rng, N * Tt)
    df.y = 0.5 .* df[!, varnames[1]] .- 0.3 .* df[!, varnames[2]] .+ randn(rng, N * Tt)
    xtset(df, :id, :time)
end

@testset "Plotting — Reg micro (Logit / Probit / MarginalEffects)" begin
    rng = Xoshiro(45)
    X = randn(rng, 200, 2)
    xb = X * [0.8, -0.5]
    yb = Float64.((xb .+ 0.3 .* randn(rng, 200)) .> 0)

    @testset "LogitModel" begin
        m = estimate_logit(yb, X)
        p = plot_result(m)
        check_plot(p); assert_all_json_valid(p)
        @test occursin("Logit", p.html)
        @test length(panel_titles(p.html)) == 2         # sorted probs + distribution
        # red stays reserved for reference elements, not an outcome series (PLT-13).
        @test !occursin("\"name\":\"y = 0\",\"color\":\"#d62728\"", p.html)
        # hostile figure title escapes at the HTML sink (A8).
        @test !occursin("<c>", plot_result(m; title=HOSTILE_NAME).html)
    end

    @testset "ProbitModel ★" begin
        m = estimate_probit(yb, X)
        p = plot_result(m)
        check_plot(p); assert_all_json_valid(p)
        @test occursin("Probit", p.html)
        @test length(panel_titles(p.html)) == 2
        # save_path returns the PlotOutput (C8).
        tmp = tempname() * ".html"
        p2 = plot_result(m; save_path=tmp)
        @test p2 isa PlotOutput && isfile(tmp)
        rm(tmp; force=true)
    end

    @testset "MarginalEffects (Logit) ★" begin
        me = marginal_effects(estimate_logit(yb, X; varnames=["x1", "x2"]))
        @test me isa MarginalEffects{Float64}
        p = plot_result(me)
        check_plot(p); assert_all_json_valid(p)
        @test occursin("Marginal Effects", p.html)
        @test occursin("ci_lo", p.html)                 # dot-and-whisker rows
        # the intercept row (non-finite marginal effect) is dropped, not serialized.
        for (nm, lit) in extract_json_blocks(p.html)
            nm == "data" || continue
            @test !occursin(r"[:\[,]\s*NaN", lit)
        end
    end

    @testset "MarginalEffects (Probit) + escaping ★" begin
        me = marginal_effects(estimate_probit(yb, X; varnames=[HOSTILE_NAME, "x2"]))
        p = plot_result(me)
        check_plot(p); assert_all_json_valid(p)
        assert_escapes(p)                                # hostile regressor name (A7/A8)
    end

    @testset "RDD + regression diagnostics (#841 PR7)" begin
        x = randn(rng, 200)
        y = (x .> 0) .* 0.5 .+ randn(rng, 200)
        rd = estimate_rdd(y, x; cutoff=0.0)
        prd = plot_result(rd)
        check_plot(prd); assert_all_json_valid(prd)
        @test any(t -> occursin("Treatment Effect", t), panel_titles(prd.html))
        @test any(t -> occursin("90% CI", t),
                  panel_titles(plot_result(rd; conf_level=0.90).html))
        Xd = randn(rng, 200, 2)
        ed = randn(rng, 200)
        for r in (test_white(ed, Xd), test_breusch_godfrey(ed, Xd))
            p = plot_result(r)
            check_plot(p); assert_all_json_valid(p)
        end
        pw = plot_result(test_white(ed, Xd))
        @test any(t -> occursin("1/1 reject", t) || occursin("0/1 reject", t),
                  panel_titles(pw.html))
    end
end

@testset "Plotting — Micro, Panel, LDV, Diagnostics, GMM & Counterfactuals" begin
    @testset "PLT-36 micro / panel coefficient plots" begin
        rng = Xoshiro(21)
        n = 300
        X = randn(rng, n, 2)
        xb = X * [0.8, -0.5]

        @testset "PanelReg / PanelIV coef (default) + diagnostics view" begin
            pd = _laneD_panel()
            preg = estimate_panel_reg(pd, :y, [:x1, :x2])
            p = plot_result(preg)                                # view=:coef is the default
            check_plot(p); assert_all_json_valid(p)
            @test occursin("Panel Regression Coefficients", p.html)
            @test occursin("ci_lo", p.html)                      # dot-and-whisker rows
            # reconciled view=:diagnostics routes to the shared 4-panel resid figure
            pdg = plot_result(preg; view=:diagnostics)
            check_plot(pdg); assert_all_json_valid(pdg)
            @test occursin("Residual Diagnostics", pdg.html)
            @test occursin("Residual ACF", pdg.html)
            @test_throws ArgumentError plot_result(preg; view=:bogus)
            # hostile varname round-trips through the coef data literal
            pdh = _laneD_panel(varnames=(HOSTILE_NAME, "x2"))
            assert_escapes(plot_result(estimate_panel_reg(pdh, :y, [Symbol(HOSTILE_NAME), :x2])))
            # PanelIV — x2 endogenous, z the instrument
            rng = Xoshiro(31)
            Np, Tt = 8, 10
            dfi = DataFrame(id=repeat(1:Np, inner=Tt), time=repeat(1:Tt, outer=Np))
            dfi.x1 = randn(rng, Np * Tt); dfi.z = randn(rng, Np * Tt)
            dfi.x2 = 0.7 .* dfi.z .+ randn(rng, Np * Tt)
            dfi.y = 0.5 .* dfi.x1 .+ 0.4 .* dfi.x2 .+ randn(rng, Np * Tt)
            piv = estimate_panel_iv(xtset(dfi, :id, :time), :y, [:x1], [:x2], [:z])
            check_plot(plot_result(piv))                         # view=:coef default
            check_plot(plot_result(piv; view=:diagnostics))
            @test_throws ArgumentError plot_result(piv; view=:bogus)
        end

        @testset "Ordered logit coef + cutpoint note" begin
            yo = [xb[i] + randn(rng) < -0.5 ? 1 : xb[i] + randn(rng) < 0.5 ? 2 : 3 for i in 1:n]
            om = estimate_ologit(yo, X; varnames=["x1", "x2"])
            p = plot_result(om)
            check_plot(p); assert_all_json_valid(p)
            @test occursin("Ordered Model Coefficients", p.html)
            @test any(t -> occursin("Cutpoints", t), panel_titles(p.html))  # cutpoint panel
        end

        @testset "Multinomial logit per-outcome facets + category select" begin
            ym = rand(rng, 1:3, n)
            mm = estimate_mlogit(ym, X; varnames=["x1", "x2"])
            p = plot_result(mm)
            check_plot(p); assert_all_json_valid(p)
            @test length(panel_titles(p.html)) == 2              # J-1 = 2 non-base outcomes
            @test any(t -> occursin("(vs ", t), panel_titles(p.html))
            # category selection Int + label
            @test length(panel_titles(plot_result(mm; category=1).html)) == 1
            @test length(panel_titles(plot_result(mm; category="2").html)) == 1
            @test_throws ArgumentError plot_result(mm; category="nope")
        end

        @testset "Multinomial marginal effects — dots only when SE missing (C6)" begin
            ym = rand(rng, 1:3, n)
            me = marginal_effects(estimate_mlogit(ym, X; varnames=["x1", "x2"]))
            # #550: the estimator path now carries delta-method SEs → real whiskers
            @test me.se isa Matrix
            @test size(me.se) == size(me.effects)
            @test all(me.se .>= 0)
            p = plot_result(me)
            check_plot(p); assert_all_json_valid(p)
            @test !occursin("points only", p.html)
            # C6 branch survives for results without a covariance: dots only
            me0 = MultinomialMarginalEffects{Float64}(me.effects, nothing,
                                                      me.varnames, me.categories)
            p0 = plot_result(me0)
            check_plot(p0); assert_all_json_valid(p0)
            @test occursin("points only", p0.html)               # honest subtitle (C6)
        end

        @testset "OddsRatio forest plot (log x, ref = 1)" begin
            yb = Int.(xb .+ randn(rng, n) .> 0)
            orr = odds_ratio(estimate_logit(yb, X))
            p = plot_result(orr)
            check_plot(p); assert_all_json_valid(p)
            @test occursin("scaleLog", p.html)                   # log x-axis (A4 logx option)
            @test occursin("ref = 1", p.html)
            # NaN CI → null (directly-constructed OddsRatio)
            orn = _MEM.OddsRatio([1.2, 0.8], [0.1, 0.1], [1.0, NaN], [1.5, 1.0],
                ["x1", "x2"], 0.95)
            assert_nan_becomes_null(plot_result(orn))
        end

        @testset "Heckman two-equation view dispatch" begin
            Z = hcat(X, randn(rng, n))
            d = Int.(Z * [0.5, -0.3, 0.4] .+ randn(rng, n) .> 0)
            hk = estimate_heckman(xb .+ randn(rng, n), X, d, Z)
            check_plot(plot_result(hk; view=:outcome))
            check_plot(plot_result(hk; view=:selection))
            @test occursin("Selection Equation", plot_result(hk; view=:selection).html)
            @test_throws ArgumentError plot_result(hk; view=:bogus)
        end

        @testset "Tobit / TruncReg / CointReg coef plots" begin
            tb = estimate_tobit(max.(xb .+ randn(rng, n), 0.0), X; lower=0.0)
            check_plot(plot_result(tb)); assert_all_json_valid(plot_result(tb))
            tr = estimate_truncreg(xb .+ randn(rng, n) .+ 5.0, X; lower=0.0)
            check_plot(plot_result(tr))
            Tc = 100
            xc = cumsum(randn(rng, Tc))
            cr = estimate_cointreg(1.5 .* xc .+ randn(rng, Tc), xc)
            check_plot(plot_result(cr))
        end

        @testset "PMG long-run coefficients" begin
            Np, Tp2 = 6, 30
            dfp = DataFrame(id=repeat(1:Np, inner=Tp2), time=repeat(1:Tp2, outer=Np))
            dfp.x = randn(rng, Np * Tp2)
            dfp.y = zeros(Np * Tp2)
            for i in 1:Np
                off = (i - 1) * Tp2
                for t in 2:Tp2
                    dfp.y[off+t] = 0.5 * dfp.y[off+t-1] + 0.4 * dfp.x[off+t] + 0.1 * randn(rng)
                end
            end
            pmg = estimate_pmg(xtset(dfp, :id, :time), :y, :x)
            p = plot_result(pmg)
            check_plot(p)
            @test occursin("Long-run Coefficients", p.html)
        end

        @testset "SUR / 3SLS one panel per equation" begin
            Ts = 80
            X1 = hcat(ones(Ts), randn(rng, Ts)); X2 = hcat(ones(Ts), randn(rng, Ts))
            y1 = X1 * [1.0, 0.5] .+ randn(rng, Ts); y2 = X2 * [0.5, -0.3] .+ randn(rng, Ts)
            sur = estimate_sur([(y1, X1), (y2, X2)])
            p = plot_result(sur)
            check_plot(p); assert_all_json_valid(p)
            @test length(panel_titles(p.html)) == 2              # one panel per equation
            tsls = estimate_3sls([(y1, X1), (y2, X2)], hcat(ones(Ts), randn(rng, Ts, 3)))
            @test length(panel_titles(plot_result(tsls).html)) == 2
        end

        @testset "Models-A coef/bounds/paths (#841 PR6)" begin
            n = 120
            X = randn(rng, n, 2)
            y = X * [0.8, -0.5] .+ randn(rng, n)
            am = estimate_ardl(y, X; p=1, q=1, case=3)
            bt = test_bounds(am)
            lr = long_run(am)
            for p in (plot_result(am), plot_result(bt), plot_result(lr))
                check_plot(p)
                assert_all_json_valid(p)
            end
            @test any(t -> occursin("case 3", t), panel_titles(plot_result(am).html))
            @test any(t -> occursin("I(0)", t), series_names(plot_result(bt).html))
            @test any(t -> occursin("Long-Run", t), panel_titles(plot_result(lr).html))
            yp = max.(0, round.(Int, 2 .+ X * [0.5, -0.3] .+ 0.5 .* randn(rng, n)))
            for p in (plot_result(estimate_poisson(yp, X)),
                      plot_result(estimate_negbin(yp, X)))
                check_plot(p)
                assert_all_json_valid(p)
            end
            qm = estimate_qreg(y, X, [0.25, 0.5, 0.75])
            pq = plot_result(qm)
            check_plot(pq); assert_all_json_valid(pq)
            @test any(t -> occursin("Paths", t), panel_titles(pq.html))
            pr = plot_result(estimate_robust(y, X))
            check_plot(pr); assert_all_json_valid(pr)
            @test length(panel_titles(pr.html)) == 2             # coef + weights
            @test any(t -> occursin("90% CI", t),
                      panel_titles(plot_result(am; conf_level=0.90).html))
            ids = repeat(1:20; inner=6); ts = repeat(1:6; outer=20)
            x1 = randn(rng, 120)
            yb = Int.(x1 .+ randn(rng, 120) .> 0)
            pd = xtset(DataFrame(id=ids, t=ts, x1=x1, y=yb), :id, :t)
            for p in (plot_result(estimate_panel_logit(pd, :y, [:x1])),
                      plot_result(estimate_panel_probit(pd, :y, [:x1])))
                check_plot(p)
                assert_all_json_valid(p)
            end
            xc = cumsum(randn(rng, 60))
            id2 = repeat(1:3; inner=20); t2 = repeat(1:20; outer=3)
            pc = estimate_panel_cointreg(cumsum(randn(rng, 60)), cumsum(randn(rng, 60)),
                                     id2, t2)
            ppc = plot_result(pc)
            check_plot(ppc); assert_all_json_valid(ppc)
            @test any(t -> occursin("N=3", t), panel_titles(ppc.html))
        end

        @testset "NARDL symmetry p-values (#841 PR7)" begin
            ns = NARDLSymmetryTest([1], ["x1"], [5.0], [0.025], [0.03],
                                   [1.2], [0.27], [0.28], [0.8], [0.3], 1, 90)
            pns = plot_result(ns)
            check_plot(pns); assert_all_json_valid(pns)
            @test any(t -> occursin("2/4 reject", t), panel_titles(pns.html))
            @test any(t -> occursin("θ", t), panel_titles(pns.html))
            yn = cumsum(randn(rng, 120))
            nm = estimate_nardl(yn, randn(rng, 120, 1); p=1, q=1)
            check_plot(plot_result(test_symmetry(nm)))
        end
    end

    @testset "PLT-24/37 RegModel Diagnostics & GMM Moment Fit" begin
        rng = Xoshiro(2437)
        @testset "RegModel (shared helper, no scale-clone)" begin
            X = randn(rng, 80, 3); y = X * [1.0, -0.5, 0.3] .+ randn(rng, 80)
            m = estimate_reg(y, X)
            p = plot_result(m)                       # :diagnostics is the only view
            check_plot(p)
            assert_all_json_valid(p)
            # Four panels from the shared helper; no bespoke bar-histogram scale-clone.
            @test length(panel_titles(p.html)) >= 4
            @test occursin("Residual ACF", p.html)
            @test_throws ArgumentError plot_result(m; view=:bogus)
        end

        @testset "GMMModel moment discrepancy bar + J note" begin
            n = 300; X = randn(rng, n, 2); yv = X * [1.0, -0.5] .+ randn(rng, n)
            Z = hcat(X, randn(rng, n)); data = hcat(yv, Z)     # 3 moments, 2 params (over-id)
            mfn(theta, d) = begin
                y_d = d[:, 1]; X_d = d[:, 2:3]; Zd = d[:, 2:4]
                Zd .* (y_d - X_d * theta)
            end
            g = estimate_gmm(mfn, [0.0, 0.0], data; weighting=:two_step)
            p = plot_result(g)
            check_plot(p); assert_all_json_valid(p)
            @test occursin("J =", p.html) && occursin("df = 1", p.html)   # over-id df
            # figure title escapes a hostile user title (HTML sink)
            ph = plot_result(g; title=HOSTILE_NAME)
            @test !occursin("<c>", ph.html)
        end
    end

    @testset "Counterfactual & Micro / Weak-IV" begin
        rng = Xoshiro(9684)
        H_cf = 6
        Tx = [randn(rng, H_cf, 2), randn(rng, H_cf, 2)]
        Tz = [randn(rng, H_cf, 2)]
        Txd = [randn(rng, H_cf, 2, 12), randn(rng, H_cf, 2, 12)]
        pce = PolicyCausalEffects(
            outcomes=[:Y, Symbol(HOSTILE_NAME)], instruments=[:R],
            Theta_x=Tx, Theta_z=Tz, Theta_x_draws=Txd,
            shock_labels=["MP", "Supply"],
        )
        p_ce = plot_result(pce; ncols=2)
        _check_reg_svg(p_ce)
        _check_reg_svg(plot_result(pce; kind=:instruments))
        @test_throws ArgumentError plot_result(pce; kind=:bogus)
        @test_throws ArgumentError plot_result(pce; conf_level=1.5)

        bp = BaselinePath{Float64}(
            [:Y, Symbol(HOSTILE_NAME)], [:R],
            [randn(rng, H_cf), randn(rng, H_cf)], [randn(rng, H_cf)],
            [randn(rng, H_cf, 10), randn(rng, H_cf, 10)], [randn(rng, H_cf, 10)],
            H_cf, "Baseline",
        )
        p_bp = plot_result(bp)
        _check_reg_svg(p_bp)
        @test occursin("\"x\":1", p_bp.html) && occursin("\"x\":$(H_cf)", p_bp.html)
        @test !occursin("\"x\":0", p_bp.html)
        _check_reg_svg(plot_result(bp; kind=:instruments))
        @test_throws ArgumentError plot_result(bp; kind=:bogus)

        pf = PolicyForecast{Float64}(
            [:Y, Symbol(HOSTILE_NAME)],
            [randn(rng, H_cf), randn(rng, H_cf)],
            [randn(rng, H_cf, 10), randn(rng, H_cf, 10)],
            H_cf, "2024Q4",
        )
        p_pf = plot_result(pf; var=:Y)
        _check_reg_svg(p_pf)
        @test occursin("\"x\":1", p_pf.html) && occursin("\"x\":$(H_cf)", p_pf.html)
        @test !occursin("\"x\":0", p_pf.html)

        X_reg = hcat(ones(50), randn(rng, 50, 3))
        y_reg = X_reg * [1.0, 0.5, 0.0, 0.0] .+ 0.2 .* randn(rng, 50)
        sel = select_variables(y_reg, X_reg; method=:forward, criterion=:bic)
        _check_reg_svg(plot_result(sel))
        _check_reg_svg(plot_result(sel; view=:final))
        @test_throws ArgumentError plot_result(sel; view=:bogus)

        wcb = WildClusterBootstrap{Float64}(
            HOSTILE_NAME, 2, 0.42, 0.0, 2.15, 0.032, 0.034, 0.041,
            0.05, 0.79, 0.95, randn(rng, 200), 200, 12, :rademacher, true, false,
        )
        _check_reg_svg(plot_result(wcb); expect_single=true)
        @test_throws ArgumentError plot_result(wcb; n_bins=0)

        ar_disc = AndersonRubinCI{Float64}(
            [(-0.5, 0.2), (0.8, 1.4)], false, false, true, 0.95, 3.84,
            -1.0, 2.0, -0.1, 0.9, 0.4, 1, :chi2, HOSTILE_NAME,
        )
        _check_reg_svg(plot_result(ar_disc); expect_single=true)
        ar_unb = AndersonRubinCI{Float64}(
            [(-Inf, 0.3), (1.1, Inf)], false, false, false, 0.95, 3.84,
            -2.0, 2.0, 0.1, 0.8, 0.45, 1, :chi2, "slope",
        )
        _check_reg_svg(plot_result(ar_unb); expect_single=true)

        H_iv = 4
        H_iv_rows = H_iv + 1
        lpiv = LPIVARBand{Float64}(
            [-0.5 0.1; -Inf 0.0; -0.4 -0.1; -0.3 -0.2; -0.2 -0.2],
            [0.8 0.9; Inf 0.8; 0.6 0.7; 0.5 0.6; 0.4 0.5],
            Matrix{Vector{Tuple{Float64,Float64}}}(undef, H_iv_rows, 2),
            Bool[true true; false true; true true; true true; true true],
            falses(H_iv_rows, 2),
            fill(-0.2, H_iv_rows, 2), fill(0.6, H_iv_rows, 2),
            [0.2 0.5; 0.1 0.4; 0.05 0.3; 0.02 0.2; 0.0 0.1],
            fill(0, H_iv_rows, 2), H_iv, 0.90, 2.71, 1,
            ["Output", HOSTILE_NAME], "MP",
        )
        p_lpiv = plot_result(lpiv)
        svg_lpiv = _check_reg_svg(p_lpiv)
        @test occursin("unbounded", p_lpiv.html)
        @test occursin("\"x\":0", p_lpiv.html)
        @test occursin("\"x\":4", p_lpiv.html)

        # Export round-trip verification (.svg, .png, .pdf)
        mktempdir() do d
            fsvg = joinpath(d, "pce.svg")
            fpng = joinpath(d, "pce.png")
            fpdf = joinpath(d, "pce.pdf")
            save_plot(p_ce, fsvg)
            save_plot(p_ce, fpng; dpi=120)
            save_plot(p_ce, fpdf)
            @test startswith(read(fsvg, String), "<?xml version=\"1.0\"")
            @test read(fpng)[1:8] == UInt8[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]
            @test startswith(String(read(fpdf)[1:8]), "%PDF-1.")
        end
    end

    @testset "Wave 5B E5: Student-t CI parity in plot_result for Panel/SUR/3SLS/Robust" begin
        rng = Xoshiro(111205)
        # Small sample so Student-t critical value is visibly wider than Normal z
        n_rob = 14
        X_rob = hcat(ones(n_rob), randn(rng, n_rob, 2))
        y_rob = X_rob * [1.0, 2.0, -1.5] .+ 0.3 .* randn(rng, n_rob)
        m_rob = estimate_robust(y_rob, X_rob; varnames=["const", "x1", "x2"])
        p_rob = plot_result(m_rob; conf_level=0.95)
        check_plot(p_rob)
        ci_rob = confint(m_rob; level=0.95)
        # Extract first slope CI from plot JSON and confirm exact TDist match (not Normal z)
        m_lo = match(r"\"name\":\"x1\",\"effect\":[^,]+,\"ci_lo\":([^,]+),\"ci_hi\":([^}]+)", p_rob.html)
        @test m_lo !== nothing
        @test parse(Float64, m_lo.captures[1]) ≈ ci_rob[2, 1] atol=1e-6
        @test parse(Float64, m_lo.captures[2]) ≈ ci_rob[2, 2] atol=1e-6

        # PanelRegModel & PanelIVModel (small N*T so TDist(dof_residual) differs clearly from Normal)
        df_p = DataFrame(
            id=repeat(1:4; inner=5),
            t=repeat(1:5, 4),
            x=randn(rng, 20),
            z=randn(rng, 20),
        )
        df_p.x_end = 0.7 .* df_p.z .+ 0.3 .* randn(rng, 20)
        df_p.y = 1.5 .* df_p.x .+ 0.8 .* df_p.x_end .+ 0.4 .* randn(rng, 20)
        pd_sm = xtset(df_p, :id, :t)
        m_pr = estimate_panel_reg(pd_sm, :y, [:x]; model=:fe)
        p_pr = plot_result(m_pr; conf_level=0.95)
        ci_pr = confint(m_pr; level=0.95)
        m_pr_ci = match(r"\"name\":\"x\",\"effect\":[^,]+,\"ci_lo\":([^,]+),\"ci_hi\":([^}]+)", p_pr.html)
        @test m_pr_ci !== nothing
        @test parse(Float64, m_pr_ci.captures[1]) ≈ ci_pr[1, 1] atol=1e-6
        @test parse(Float64, m_pr_ci.captures[2]) ≈ ci_pr[1, 2] atol=1e-6

        m_piv = estimate_panel_iv(pd_sm, :y, [:x], [:x_end], [:z]; model=:fe)
        p_piv = plot_result(m_piv; conf_level=0.95)
        ci_piv = confint(m_piv; level=0.95)
        idx_end = findfirst(==("x_end"), m_piv.varnames)
        @test idx_end !== nothing
        m_piv_ci = match(r"\"name\":\"x_end\",\"effect\":[^,]+,\"ci_lo\":([^,]+),\"ci_hi\":([^}]+)", p_piv.html)
        @test m_piv_ci !== nothing
        @test parse(Float64, m_piv_ci.captures[1]) ≈ ci_piv[idx_end, 1] atol=1e-6
        @test parse(Float64, m_piv_ci.captures[2]) ≈ ci_piv[idx_end, 2] atol=1e-6

        # SURModel & ThreeSLSModel (per-equation TDist(nobs - k_j))
        n_s = 14
        X_s1 = hcat(ones(n_s), randn(rng, n_s))
        X_s2 = hcat(ones(n_s), randn(rng, n_s))
        Z_s = hcat(ones(n_s), randn(rng, n_s, 3))
        y_s1 = X_s1 * [1.0, 0.8] .+ 0.3 .* randn(rng, n_s)
        y_s2 = X_s2 * [-0.5, 1.2] .+ 0.3 .* randn(rng, n_s)
        m_sur = estimate_sur([(y_s1, X_s1, ["const", "x1"]), (y_s2, X_s2, ["const", "x2"])])
        p_sur = plot_result(m_sur; conf_level=0.95)
        ci_sur = confint(m_sur; level=0.95)
        m_sur_ci = match(r"\"name\":\"x1\",\"effect\":[^,]+,\"ci_lo\":([^,]+),\"ci_hi\":([^}]+)", p_sur.html)
        @test m_sur_ci !== nothing
        @test parse(Float64, m_sur_ci.captures[1]) ≈ ci_sur[2, 1] atol=1e-6
        @test parse(Float64, m_sur_ci.captures[2]) ≈ ci_sur[2, 2] atol=1e-6

        m_3sls = estimate_3sls([(y_s1, X_s1, ["const", "x1"]), (y_s2, X_s2, ["const", "x2"])], Z_s)
        p_3sls = plot_result(m_3sls; conf_level=0.95)
        ci_3sls = confint(m_3sls; level=0.95)
        m_3sls_ci = match(r"\"name\":\"x1\",\"effect\":[^,]+,\"ci_lo\":([^,]+),\"ci_hi\":([^}]+)", p_3sls.html)
        @test m_3sls_ci !== nothing
        @test parse(Float64, m_3sls_ci.captures[1]) ≈ ci_3sls[2, 1] atol=1e-6
        @test parse(Float64, m_3sls_ci.captures[2]) ≈ ci_3sls[2, 2] atol=1e-6
    end
end
