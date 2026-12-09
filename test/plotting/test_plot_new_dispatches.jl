# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Verification tests for the 26 priority `plot_result` dispatches added in PDES-06 (#968),
checking HTML safety, JSON validity, static SVG generation (zero `var(--mem-`, zero
`<script`, zero `NaN`), keyword selectors, error guards, and PNG/PDF round-trips.
"""

using Test, Random
using MacroEconometricModels
const M = MacroEconometricModels

isdefined(@__MODULE__, :check_plot) ||
    include(joinpath(@__DIR__, "plot_test_helpers.jl"))

function _check_pdes06_plot(p::PlotOutput; check_svg::Bool=true, expect_single::Bool=false)
    check_plot(p)
    assert_all_json_valid(p)
    if expect_single
        m_ft = match(r"<div class=\"figure-title\">([^<]+)</div>", p.html)
        if m_ft !== nothing
            @test !occursin("<div class=\"panel-title\">$(m_ft.captures[1])</div>", p.html)
        end
    end
    if check_svg
        svg = render_svg(p)
        @test startswith(svg, "<?xml version=\"1.0\" encoding=\"UTF-8\"?>")
        @test occursin("xmlns=\"http://www.w3.org/2000/svg\"", svg)
        @test !occursin("var(--mem-", svg)
        @test !occursin("<script", svg)
        @test !occursin("NaN", svg)
        return svg
    end
    return ""
end

@testset "PDES-06 New Priority plot_result Dispatches (#968)" begin
    rng = Xoshiro(968)

    # -------------------------------------------------------------------------
    # 1. Bayesian & Quantile Macro (6 types)
    # -------------------------------------------------------------------------
    @testset "Bayesian & Quantile Macro" begin
        Y_tv = randn(rng, 40, 2)
        tvp = TVPVARPosterior{Float64}(
            0.05 .* randn(rng, 10, 30, 10),
            0.05 .* randn(rng, 10, 30, 1),
            -0.5 .+ 0.2 .* randn(rng, 10, 30, 2),
            fill(0.01, 10, 10, 10),
            fill(0.01, 10, 1, 1),
            fill(0.02, 10, 2),
            Y_tv, 2, 2, 30, 8, true, true,
            ["GDP", HOSTILE_NAME],
        )
        p_tv_v = _check_pdes06_plot(plot_result(tvp))
        @test occursin("Stochastic Volatility", p_tv_v)
        p_tv_s = _check_pdes06_plot(plot_result(tvp; var="GDP", dates=["t$i" for i in 1:40]))
        @test occursin("t11", p_tv_s)
        _check_pdes06_plot(plot_result(tvp; view=:coefficients, var=HOSTILE_NAME, stat=:mean, draws=5))
        @test_throws ArgumentError plot_result(tvp; view=:bogus)
        @test_throws ArgumentError plot_result(tvp; stat=:bogus)

        mf = MFVARPosterior{Float64}(
            0.05 .* randn(rng, 10, 5, 2),
            fill(0.1, 10, 2, 2),
            randn(rng, 10, 24, 2),
            randn(rng, 24, 2),
            2, 2, 24, [2], 3, [:average],
            ["M_ind", HOSTILE_NAME],
        )
        _check_pdes06_plot(plot_result(mf))
        _check_pdes06_plot(plot_result(mf; vars=["M_ind", HOSTILE_NAME],
                                       dates=["2020M$i" for i in 1:24], shade=[("2020M2", "2020M5")]))
        @test_throws ArgumentError plot_result(mf; stat=:bogus)

        mh = MinnesotaHyperparameters{Float64}(0.25, 1.1, 0.9, 1.0, 0.5)
        glp = GLPHyperparameters{Float64}(mh, -120.4, -122.1, true, false, 18, -130.0)
        p_glp = plot_result(glp)
        svg_glp = _check_pdes06_plot(p_glp; expect_single=true)
        @test occursin("const orientation = 'h';", p_glp.html)
        @test occursin("log ML = -120.4", svg_glp)

        Y_qv = randn(rng, 80, 2)
        qv = estimate_qvar(Y_qv, 1, [0.25, 0.50, 0.75]; cov_type=:none, seed=11)
        _check_pdes06_plot(plot_result(qv))
        _check_pdes06_plot(plot_result(qv; eq=2, conf_level=0.90))

        X_qf = randn(rng, 60, 8)
        qf = estimate_qfavar(X_qf, [8], 1, 1, [0.25, 0.50, 0.75]; method=:two_step, seed=12)
        _check_pdes06_plot(plot_result(qf))
        _check_pdes06_plot(plot_result(qf; view=:coefficients))
        @test_throws ArgumentError plot_result(qf; view=:bogus)

        qvb = estimate_qfavar(X_qf, [8], 1, 1, [0.25, 0.50]; method=:vb,
                              vb_maxiter=15, n_draws=12, seed=13)
        _check_pdes06_plot(plot_result(qvb))
        _check_pdes06_plot(plot_result(qvb; view=:coefficients))
        @test_throws ArgumentError plot_result(qvb; view=:bogus)
    end

    # -------------------------------------------------------------------------
    # 2. Forecast Types (4 types)
    # -------------------------------------------------------------------------
    @testset "MIDAS / Nonlinear / Nowcast Forecasts" begin
        hist_u = cumsum(randn(rng, 24))
        qdates = ["$(2018 + (k - 1) ÷ 4)Q$(mod1(k, 4))" for k in 1:24]

        mfc = MIDASForecast{Float64}([1.0, 1.2, 1.3, 1.4], [0.7, 0.8, 0.9, 1.0],
                                     [1.3, 1.6, 1.7, 1.8], [0.15, 0.2, 0.2, 0.2], 4, 0.95)
        p_mfc = plot_result(mfc; history=hist_u, n_history=12, dates=qdates,
                            shade=[("2023Q1", "2024Q2")])
        _check_pdes06_plot(p_mfc; expect_single=true)
        @test occursin("2024Q1", p_mfc.html)
        @test occursin("var(--mem-forecast-tint)", p_mfc.html)

        tfc = ThresholdForecast{Float64}([0.5, 0.7, 0.8], [0.2, 0.3, 0.3],
                                         [0.8, 1.1, 1.3], [0.15, 0.2, 0.25], 3, 0.90, 200)
        _check_pdes06_plot(plot_result(tfc; history=hist_u, n_history=10); expect_single=true)

        sfc = STARForecast{Float64}([0.4, 0.6, 0.7], [0.1, 0.2, 0.2],
                                    [0.7, 1.0, 1.2], [0.15, 0.2, 0.25], 3, 0.95, 200)
        _check_pdes06_plot(plot_result(sfc); expect_single=true)

        nfc_vec = NowcastForecast{Float64}([0.5, 0.6, 0.7], 3, 1, ["GDP"])
        _check_pdes06_plot(plot_result(nfc_vec; history=hist_u, n_history=8, dates=qdates);
                           expect_single=true)
        nfc_mat = NowcastForecast{Float64}(randn(rng, 4, 2), 4, nothing, ["GDP", HOSTILE_NAME])
        _check_pdes06_plot(plot_result(nfc_mat; vars=["GDP", HOSTILE_NAME]))
    end

    # -------------------------------------------------------------------------
    # 3. HA / SSJ / DCEGM / CT / OLG Transitions (9 types)
    # -------------------------------------------------------------------------
    @testset "HA / SSJ / DCEGM / CT / OLG" begin
        ssj = SSJImpulseResponse{Float64}(
            Dict(:Y => randn(rng, 10), :C => randn(rng, 10)),
            Dict(:Y => randn(rng, 10), :C => randn(rng, 10)),
            Dict(:Y => 0.1 .* randn(rng, 10), :C => 0.1 .* randn(rng, 10)),
            Dict(:Z => 0.01 .* (0.8 .^ (0:9))),
            [:Y, :C], Symbol[], 2, 10, Dict(:Y => 1e-10),
        )
        _check_pdes06_plot(plot_result(ssj))
        _check_pdes06_plot(plot_result(ssj; var=:Y, show_decomposition=true))
        @test_throws ArgumentError plot_result(ssj; var=:nonexistent)

        hdg = HAGridDiagnostics{Float64}(0.0, 40.0, 50, 5, 1e-7, 0.01, 2, 3,
                                         1e-8, 1e-8, 3.0, 3.0, 1e-7, 1e-7, 2.5,
                                         1e-6, 1e-6, true)
        p_hdg = plot_result(hdg)
        _check_pdes06_plot(p_hdg; expect_single=true)
        @test occursin("const orientation = 'h';", p_hdg.html)

        prob_d = dcegm_retirement_model(; n_a=15, n_periods=4, a_max=30.0)
        firm_d = DCEGMFirm()
        eq_d = dcegm_steady_state(prob_d, firm_d; r_bounds=(0.06, 0.14), tol=1e-3, max_iter=15)
        _check_pdes06_plot(plot_result(eq_d))
        _check_pdes06_plot(plot_result(eq_d; view=:distribution))
        _check_pdes06_plot(plot_result(eq_d; view=:policy))
        @test_throws ArgumentError plot_result(eq_d; view=:bogus)

        dist_d = eq_d.distribution
        _check_pdes06_plot(plot_result(dist_d; view=:aggregates))
        _check_pdes06_plot(plot_result(dist_d; view=:shares))
        _check_pdes06_plot(plot_result(dist_d; view=:wealth, period=2))
        @test_throws ArgumentError plot_result(dist_d; view=:bogus)
        @test_throws ArgumentError plot_result(dist_d; view=:wealth, period=999)

        tr_d = dcegm_mit(eq_d, [1.0, 1.02, 1.01, 1.0]; hh_max_iter=80, hh_tol=1e-4)
        _check_pdes06_plot(plot_result(tr_d))
        _check_pdes06_plot(plot_result(tr_d; vars=[:Y, :K]))

        fs = khan_thomas_example(; n_k=8, n_eps=2)
        kt_ss = khan_thomas_steady_state(fs; max_iter=8, tol=5e-3, vfi_tol=1e-4, vfi_max_iter=30)
        kt_Z = [kt_ss.firm.Z * (1 + 0.01 * kt_ss.firm.rho_z^(t - 1)) for t in 1:4]
        kt_tr = khan_thomas_mit(kt_ss, kt_Z)
        _check_pdes06_plot(plot_result(kt_tr; vars=[:Z, :Y, :K]))

        isys = IntermediarySystem(; n_min=0.08, n_max=6.0, n_n=11, n_xi=2, rho_xi=0.55,
                                  sigma_xi=0.08, kappa=1.0, beta=0.99, sigma=0.94,
                                  lambda=0.20, zeta1=0.02, zeta2=2.0, R=1.01,
                                  rk=0.05, Z=0.25, alpha=0.33)
        int_ss = intermediary_steady_state(isys; tol=5e-3, max_iter=8, pe_max_iter=50, pe_tol=1e-4)
        int_tr = intermediary_mit(int_ss, fill(isys.Z, 4); pe_max_iter=30, pe_tol=1e-4)
        _check_pdes06_plot(plot_result(int_tr; vars=[:Z, :Y, :L]))

        ct_tr = CTTwoAssetTransition{Float64}(
            collect(0.0:1.0:5.0), fill(1.0, 6), fill(3.0, 6),
            fill(0.05, 6), fill(0.02, 6), fill(1.2, 6), fill(1.0, 6),
            fill(0.9, 6), true, 4,
        )
        _check_pdes06_plot(plot_result(ct_tr; vars=[:K, :B, :C]))

        lc = LifeCycleOLG(; J=10, J_retire=7, survival=0.995,
                          income=IncomeProcess{Float64}(ones(1, 1), [1.0], [1.0], :income),
                          a_max=30.0, n_a=20, beta=0.97, sigma=2.0,
                          replacement=0.0, n_pop=0.0)
        lc_ss = lifecycle_steady_state(lc; r_bounds=(-0.01, 0.15), tol=1e-3, max_iter=20)
        lc_tr = lifecycle_transition(lc, 0.95 * lc_ss.K; H=4, ss=lc_ss, tol=1e-3, max_iter=12)
        _check_pdes06_plot(plot_result(lc_tr; vars=[:Y, :K, :r]))
    end

    # -------------------------------------------------------------------------
    # 4. Counterfactual, Selection, Wild Bootstrap & Weak-IV (7 types)
    # -------------------------------------------------------------------------
    @testset "Counterfactual & Micro / Weak-IV" begin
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
        _check_pdes06_plot(p_ce)
        _check_pdes06_plot(plot_result(pce; kind=:instruments))
        @test_throws ArgumentError plot_result(pce; kind=:bogus)
        @test_throws ArgumentError plot_result(pce; conf_level=1.5)

        bp = BaselinePath{Float64}(
            [:Y, Symbol(HOSTILE_NAME)], [:R],
            [randn(rng, H_cf), randn(rng, H_cf)], [randn(rng, H_cf)],
            [randn(rng, H_cf, 10), randn(rng, H_cf, 10)], [randn(rng, H_cf, 10)],
            H_cf, "Baseline",
        )
        _check_pdes06_plot(plot_result(bp))
        _check_pdes06_plot(plot_result(bp; kind=:instruments))
        @test_throws ArgumentError plot_result(bp; kind=:bogus)

        pf = PolicyForecast{Float64}(
            [:Y, Symbol(HOSTILE_NAME)],
            [randn(rng, H_cf), randn(rng, H_cf)],
            [randn(rng, H_cf, 10), randn(rng, H_cf, 10)],
            H_cf, "2024Q4",
        )
        _check_pdes06_plot(plot_result(pf; var=:Y))

        X_reg = hcat(ones(50), randn(rng, 50, 3))
        y_reg = X_reg * [1.0, 0.5, 0.0, 0.0] .+ 0.2 .* randn(rng, 50)
        sel = select_variables(y_reg, X_reg; method=:forward, criterion=:bic)
        _check_pdes06_plot(plot_result(sel))
        _check_pdes06_plot(plot_result(sel; view=:final))
        @test_throws ArgumentError plot_result(sel; view=:bogus)

        wcb = WildClusterBootstrap{Float64}(
            HOSTILE_NAME, 2, 0.42, 0.0, 2.15, 0.032, 0.034, 0.041,
            0.05, 0.79, 0.95, randn(rng, 200), 200, 12, :rademacher, true, false,
        )
        _check_pdes06_plot(plot_result(wcb); expect_single=true)
        @test_throws ArgumentError plot_result(wcb; n_bins=0)

        ar_disc = AndersonRubinCI{Float64}(
            [(-0.5, 0.2), (0.8, 1.4)], false, false, true, 0.95, 3.84,
            -1.0, 2.0, -0.1, 0.9, 0.4, 1, :chi2, HOSTILE_NAME,
        )
        _check_pdes06_plot(plot_result(ar_disc); expect_single=true)
        ar_unb = AndersonRubinCI{Float64}(
            [(-Inf, 0.3), (1.1, Inf)], false, false, false, 0.95, 3.84,
            -2.0, 2.0, 0.1, 0.8, 0.45, 1, :chi2, "slope",
        )
        _check_pdes06_plot(plot_result(ar_unb); expect_single=true)

        H_iv = 5
        lpiv = LPIVARBand{Float64}(
            [-0.5 0.1; -Inf 0.0; -0.4 -0.1; -0.3 -0.2; -0.2 -0.2],
            [0.8 0.9; Inf 0.8; 0.6 0.7; 0.5 0.6; 0.4 0.5],
            Matrix{Vector{Tuple{Float64,Float64}}}(undef, H_iv, 2),
            Bool[true true; false true; true true; true true; true true],
            falses(H_iv, 2),
            fill(-0.2, H_iv, 2), fill(0.6, H_iv, 2),
            [0.2 0.5; 0.1 0.4; 0.05 0.3; 0.02 0.2; 0.0 0.1],
            fill(0, H_iv, 2), H_iv, 0.90, 2.71, 1,
            ["Output", HOSTILE_NAME], "MP",
        )
        p_lpiv = plot_result(lpiv)
        svg_lpiv = _check_pdes06_plot(p_lpiv)
        @test occursin("unbounded", p_lpiv.html)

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
end
