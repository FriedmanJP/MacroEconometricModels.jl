# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, Random, MacroEconometricModels
isdefined(@__MODULE__, :check_plot) || include(joinpath(@__DIR__, "plot_test_helpers.jl"))

const MEM = MacroEconometricModels
const _MEM = MacroEconometricModels

function _ts_first_data(html::AbstractString)
    for (nm, lit) in extract_json_blocks(html)
        nm == "data" && return assert_strict_json(lit)
    end
    return Any[]
end

function _ts_first_data_key(html::AbstractString, key::AbstractString)
    for (nm, lit) in extract_json_blocks(html)
        nm == "data" || continue
        val, _ = _tj_parse_value(lit, firstindex(lit))
        return Float64[Float64(o[key]) for o in val if o isa AbstractDict && haskey(o, key) && o[key] !== nothing]
    end
    return Float64[]
end

function _check_ts_svg(p::PlotOutput; expect_single::Bool=false)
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

@testset "Plotting — Forecasts / Filters" begin
    rng = Xoshiro(43)

    # =========================================================================
    # Forecast dispatches
    # =========================================================================
    @testset "ARIMAForecast (+ history)" begin
        y = randn(rng, 200)
        fc = forecast(estimate_ar(y, 2), 20)
        p = plot_result(fc)
        check_plot(p); assert_all_json_valid(p)
        # forecast-history context available for every forecast type (PLT-18)
        check_plot(plot_result(fc; history=y, n_history=30))
    end

    @testset "VolatilityForecast (+ history)" begin
        gm = estimate_garch(randn(rng, 300), 1, 1)
        fc = forecast(gm, 10)
        check_plot(plot_result(fc)); assert_all_json_valid(plot_result(fc))
        check_plot(plot_result(fc; history=gm.conditional_variance))
    end

    @testset "VECMForecast" begin
        vecm_m = estimate_vecm(cumsum(randn(rng, 150, 3), dims=1), 2; rank=1)
        fc = forecast(vecm_m, 10)
        p = plot_result(fc)
        check_plot(p); assert_all_json_valid(p)
        # Int + String selection (C3 — VECMForecast carries names).
        check_plot(plot_result(fc; var=1))
        check_plot(plot_result(fc; var="y2"))
        @test_throws ArgumentError plot_result(fc; var="nope")
        @test_throws ArgumentError plot_result(fc; var=99)
    end

    @testset "FactorForecast (observable + factor)" begin
        fm = estimate_dynamic_factors(randn(rng, 200, 20), 2, 1)
        fc = forecast(fm, 10)
        check_plot(plot_result(fc)); assert_all_json_valid(plot_result(fc))
        check_plot(plot_result(fc; view=:observable, var=1))
        p = plot_result(fc; view=:factor)
        check_plot(p)
        @test occursin("Factor", p.html)
        @test_throws ArgumentError plot_result(fc; view=:bogus)
    end

    @testset "LPForecast" begin
        lp = estimate_lp(randn(rng, 100, 3), 1, 10; lags=2)
        shock_path = zeros(10); shock_path[1] = 1.0
        fc = forecast(lp, shock_path)
        p = plot_result(fc)
        check_plot(p); assert_all_json_valid(p)
    end

    @testset "VARForecast" begin
        m = estimate_var(randn(rng, 100, 3), 2)
        fc = forecast(m, 10)
        check_plot(plot_result(fc)); assert_all_json_valid(plot_result(fc))
        check_plot(plot_result(fc; var=1))
        check_plot(plot_result(fc; var="y2"))
        @test_throws ArgumentError plot_result(fc; var="nope")
    end

    @testset "BVARForecast (point_estimate=:mean)" begin
        post = estimate_bvar(randn(rng, 100, 3), 2; n_draws=100)
        fc = forecast(post, 10; point_estimate=:mean)
        p = plot_result(fc)
        check_plot(p); assert_all_json_valid(p)
        @test occursin("mean", p.html)
    end

    # =========================================================================
    # Trend-cycle filters
    # =========================================================================
    @testset "HPFilterResult" begin
        p = plot_result(filter_hp(cumsum(randn(rng, 200))))
        check_plot(p); assert_all_json_valid(p)
        @test occursin("Hodrick-Prescott", p.html)
    end

    @testset "HamiltonFilterResult (with + without original)" begin
        y = cumsum(randn(rng, 200))
        r = filter_hamilton(y)
        p = plot_result(r; original=y)
        check_plot(p); assert_all_json_valid(p)
        @test occursin("Hamilton", p.html)
        check_plot(plot_result(r))                     # no original= (phantom-original guard)
    end

    @testset "BeveridgeNelsonFilterResult" begin
        p = plot_result(filter_beveridge_nelson(cumsum(randn(rng, 200))))
        check_plot(p); assert_all_json_valid(p)
        @test occursin("Beveridge-Nelson", p.html)
    end

    @testset "BaxterKingFilterResult (with + without original)" begin
        y = cumsum(randn(rng, 200))
        p = plot_result(filter_baxter_king(y))
        check_plot(p); assert_all_json_valid(p)
        @test occursin("Baxter-King", p.html)
    end

    @testset "BoostedHPFilterResult" begin
        p = plot_result(filter_boosted_hp(cumsum(randn(rng, 200))))
        check_plot(p); assert_all_json_valid(p)
        @test occursin("Boosted HP", p.html)
    end

    # =========================================================================
    # Edge cases — history validation + flat series
    # =========================================================================
    @testset "forecast history dimension mismatch → ArgumentError" begin
        m = estimate_var(randn(rng, 100, 3), 2)
        fc = forecast(m, 10)
        @test_throws ArgumentError plot_result(fc; history=randn(rng, 40, 2))   # wrong n_vars
    end

    @testset "flat (constant) input renders" begin
        p = plot_result(filter_hp(fill(3.0, 120)))
        check_plot(p)
        for (_, lit) in extract_json_blocks(p.html)
            @test !occursin(r"[:\[,]\s*NaN", lit)
        end
    end
end

@testset "Plotting — ARIMA, Volatility & Forecast Evaluation" begin
    @testset "PLT-25 ARIMA" begin
        rng = Xoshiro(20260718)
        y = cumsum(randn(rng, 140)) .+ 0.3 .* randn(rng, 140)
        yc = y .- sum(y) / length(y)
        m = estimate_arma(yc, 2, 1)

        # :fit — fitted-vs-actual, two series, integer x, strict JSON
        pf = plot_result(m; view=:fit)
        check_plot(pf)
        assert_all_json_valid(pf)
        @test series_count(pf.html) == 2
        @test "Actual" in series_names(pf.html)
        @test "Fitted" in series_names(pf.html)

        # :acf — ACF + PACF, two panels
        pr = plot_result(m; view=:acf)
        check_plot(pr)
        assert_all_json_valid(pr)
        @test any(t -> occursin("ACF", t), panel_titles(pr.html))
        @test any(t -> occursin("PACF", t), panel_titles(pr.html))

        # :diagnostics — the shared four-panel residual figure
        pd = plot_result(m; view=:diagnostics)
        check_plot(pd)
        assert_all_json_valid(pd)
        @test length(panel_titles(pd.html)) == 4

        # :roots — stationary ARMA fit stays inside the circle (no UNSTABLE flag)
        pk = plot_result(m; view=:roots)
        check_plot(pk)
        assert_all_json_valid(pk)
        @test occursin("Inverse Roots", pk.html)
        @test !occursin("UNSTABLE", pk.html)

        # :roots — a nonstationary AR(1) (phi = 1.2) puts an inverse root OUTSIDE
        # the unit circle; assert it from the parsed data + the alert flagging.
        am = MEM.ARModel(randn(rng, 60), 1, 0.0, [1.2], 1.0, randn(rng, 59), randn(rng, 59),
                         -10.0, 1.0, 1.0, :mle, true, 1)
        pku = plot_result(am; view=:roots)
        check_plot(pku)
        assert_all_json_valid(pku)
        @test occursin("UNSTABLE", pku.html)
        @test occursin("Outside unit circle", pku.html)
        @test occursin(MEM._PLOT_ALERT, pku.html)          # alert color present
        d = _ts_first_data(pku.html)
        @test any(o -> o isa AbstractDict &&
                       (Float64(get(o, "x", 0.0))^2 + Float64(get(o, "y", 0.0))^2) > 1.0, d)

        # Unknown view → ArgumentError
        @test_throws ArgumentError plot_result(m; view=:bogus)

        # ARIMAOrderSelection — IC grid heatmap (:aic/:bic), best-cell marked
        sel = select_arima_order(y, 2, 2)
        pa = plot_result(sel; view=:aic)
        check_plot(pa)
        assert_all_json_valid(pa)
        @test occursin("sequential", pa.html)              # PLT-15 sequential ramp
        @test occursin("bestCell", pa.html)                # best-cell marker
        @test occursin("best p=$(sel.best_p_aic), q=$(sel.best_q_aic)", pa.html)

        pb = plot_result(sel; view=:bic)
        check_plot(pb)
        assert_all_json_valid(pb)

        @test_throws ArgumentError plot_result(sel; view=:nope)

        # NaN cell (a failed fit is stored as Inf; NaN behaves the same) → grey/null
        A = copy(sel.aic_matrix); A[1, 1] = NaN
        seln = MEM.ARIMAOrderSelection(sel.best_p_aic, sel.best_q_aic,
                                       sel.best_p_bic, sel.best_q_bic,
                                       A, sel.bic_matrix,
                                       sel.best_model_aic, sel.best_model_bic)
        pn = plot_result(seln; view=:aic)
        assert_nan_becomes_null(pn)
    end

    rng = Xoshiro(4402)
    # Volatility models
    # =========================================================================
    @testset "ARCHModel" begin
        p = plot_result(estimate_arch(randn(rng, 300), 2))
        check_plot(p); assert_all_json_valid(p)
        @test occursin("ARCH", p.html)
    end

    @testset "GARCHModel" begin
        p = plot_result(estimate_garch(randn(rng, 500), 1, 1))
        check_plot(p); assert_all_json_valid(p)
        @test occursin("GARCH", p.html)
    end

    @testset "EGARCHModel" begin
        p = plot_result(estimate_egarch(randn(rng, 300), 1, 1))
        check_plot(p); assert_all_json_valid(p)
        @test occursin("EGARCH", p.html)
    end

    @testset "GJRGARCHModel" begin
        p = plot_result(estimate_gjr_garch(randn(rng, 300), 1, 1))
        check_plot(p); assert_all_json_valid(p)
        @test occursin("GJR-GARCH", p.html)
    end

    @testset "SVModel" begin
        p = plot_result(estimate_sv(randn(rng, 200); n_draws=100, burnin=50))
        check_plot(p); assert_all_json_valid(p)
        @test occursin("Stochastic Volatility", p.html)
    end

    # ── Genuine gaps filled by PLT-39 ────────────────────────────────────────
    @testset "FIGARCHModel ★" begin
        m = estimate_figarch(randn(rng, 300); trunc_lag=100)
        p = plot_result(m)
        check_plot(p); assert_all_json_valid(p)
        @test occursin("FIGARCH", p.html)
        @test_throws ArgumentError plot_result(m; view=:bogus)
    end

    @testset "FIEGARCHModel ★" begin
        m = estimate_fiegarch(randn(rng, 300); trunc_lag=100)
        p = plot_result(m)
        check_plot(p); assert_all_json_valid(p)
        @test occursin("FIEGARCH", p.html)
        @test_throws ArgumentError plot_result(m; view=:bogus)
    end


    @testset "models.jl — ARCHModel plot" begin
        rng = Random.Xoshiro(9010)
        y = randn(rng, 300)
        m = estimate_arch(y, 2)
        p = plot_result(m)
        @test p isa PlotOutput
        @test occursin("ARCH", p.html)
    end

    @testset "models.jl — GARCHModel plot" begin
        rng = Random.Xoshiro(9011)
        y = randn(rng, 500)
        m = estimate_garch(y, 1, 1)
        p = plot_result(m)
        @test p isa PlotOutput
        @test occursin("GARCH", p.html)
    end

    @testset "models.jl — EGARCHModel plot" begin
        rng = Random.Xoshiro(9012)
        y = randn(rng, 300)
        m = estimate_egarch(y, 1, 1)
        p = plot_result(m)
        @test p isa PlotOutput
        @test occursin("EGARCH", p.html)
    end

    @testset "models.jl — GJRGARCHModel plot" begin
        rng = Random.Xoshiro(9013)
        y = randn(rng, 300)
        m = estimate_gjr_garch(y, 1, 1)
        p = plot_result(m)
        @test p isa PlotOutput
        @test occursin("GJR-GARCH", p.html)
    end

    @testset "models.jl — SVModel plot" begin
        rng = Random.Xoshiro(9014)
        y = randn(rng, 200)
        m = estimate_sv(y; n_draws=50, burnin=20)
        p = plot_result(m)
        @test p isa PlotOutput
        @test occursin("Stochastic Volatility", p.html)
    end

    @testset "models.jl — plot with save_path kwarg" begin
        rng = Random.Xoshiro(9020)
        y = randn(rng, 300)
        m = estimate_arch(y, 1)
        tmpfile = tempname() * ".html"
        p = plot_result(m; save_path=tmpfile)
        @test isfile(tmpfile)
        rm(tmpfile)
    end

    @testset "models.jl — plot with custom title" begin
        rng = Random.Xoshiro(9021)
        y = randn(rng, 300)
        m = estimate_garch(y, 1, 1)
        p = plot_result(m; title="Custom Title")
        @test occursin("Custom Title", p.html)
    end

    @testset "PLT-24 Time-series & Volatility Diagnostics" begin
        rng = Xoshiro(2402)
        @testset "GARCH family (standardized) + default unchanged" begin
            g = estimate_garch(randn(rng, 200), 1, 1)
            check_plot(plot_result(g))                         # :default (3-panel) intact
            @test occursin("Diagnostic", plot_result(g).html)
            pd = plot_result(g; view=:diagnostics)
            check_plot(pd); assert_all_json_valid(pd)
            @test occursin("Std. Residual", pd.html)           # standardized label
            @test_throws ArgumentError plot_result(g; view=:bogus)
            for est in (estimate_arch(randn(rng, 200), 1),
                        estimate_egarch(randn(rng, 200), 1, 1),
                        estimate_gjr_garch(randn(rng, 200), 1, 1))
                check_plot(plot_result(est; view=:diagnostics))
            end
        end

        @testset "SVModel (already standardized)" begin
            sv = estimate_sv(randn(rng, 120); n_draws=200, burnin=100)
            check_plot(plot_result(sv))                         # :default
            check_plot(plot_result(sv; view=:diagnostics))
            @test_throws ArgumentError plot_result(sv; view=:bogus)
        end

        @testset "MIDAS / Threshold / STAR / MSReg / NARDL" begin
            y = randn(rng, 200)
            check_plot(plot_result(estimate_setar(y, 1; d=1, linearity=false); view=:diagnostics))
            check_plot(plot_result(estimate_star(y, 1; type=:lstr1); view=:diagnostics))
            check_plot(plot_result(estimate_ms(y; k_regimes=2); view=:diagnostics))

            m = 3; K = 6; ny = 80
            mu = estimate_midas(randn(rng, ny), randn(rng, ny * m); m=m, K=K, weights=:umidas, p_ar=0)
            check_plot(plot_result(mu; view=:diagnostics))
            @test_throws ArgumentError plot_result(mu; view=:bogus)

            yn = cumsum(randn(rng, 120)); xn = cumsum(randn(rng, 120))
            nm = estimate_nardl(yn, reshape(xn, :, 1); asymmetric=:all, p=1, q=1, case=3)
            check_plot(plot_result(nm; view=:diagnostics))
            @test_throws ArgumentError plot_result(nm; view=:bogus)
        end
    end

    @testset "PLT-37 GARCH News Impact" begin
        rng = Xoshiro(3702)
        @testset "GARCH-family news-impact view + shocks=0 vline" begin
            for est in (estimate_garch(randn(rng, 250), 1, 1),
                        estimate_egarch(randn(rng, 250), 1, 1),
                        estimate_gjr_garch(randn(rng, 250), 1, 1),
                        estimate_igarch(randn(rng, 250), 1, 1))
                p = plot_result(est; view=:news_impact)
                check_plot(p); assert_all_json_valid(p)
                # vertical reference line at the shock=0 axis:"x"
                @test occursin("\"axis\":\"x\"", p.html)
            end
        end
    end

    @testset "PLT-38 Forecast Evaluation & Combination" begin
        rng = Xoshiro(3801)
        actual = randn(rng, 60)
        fc1 = actual .+ 0.3 .* randn(rng, 60)
        fc2 = actual .+ 0.6 .* randn(rng, 60)

        @testset "ForecastEvaluation :metrics / :theil (+ escaping)" begin
            ev = forecast_evaluate(actual, hcat(fc1, fc2);
                                   model_names=[HOSTILE_NAME, "M2"])
            pm = plot_result(ev)                        # :metrics (grouped)
            check_plot(pm); assert_all_json_valid(pm); assert_escapes(pm)
            check_plot(plot_result(ev; view=:metrics, metric="RMSE"))
            pt = plot_result(ev; view=:theil)
            check_plot(pt); assert_all_json_valid(pt)
            @test_throws ArgumentError plot_result(ev; view=:bogus)

            # ME is a signed bias, so its facet ranks by |ME| — an ascending sort would
            # crown the most negative model (#592). ME is the first facet, so the first
            # occurrence of each model name in the page belongs to it.
            ev_me = forecast_evaluate(actual, hcat(actual .+ 2.0, actual .- 0.5);
                                      model_names=["BigNegBias", "SmallPosBias"])
            @test ev_me.values[1, 1] ≈ -2.0 atol=1e-8
            @test ev_me.values[2, 1] ≈ 0.5 atol=1e-8
            for pme in (plot_result(ev_me), plot_result(ev_me; view=:metrics, metric="ME"))
                @test first(findfirst("SmallPosBias", pme.html)) <
                      first(findfirst("BigNegBias", pme.html))
            end
            # Lower-is-better metrics keep the plain ascending order
            pr = plot_result(ev_me; view=:metrics, metric="MAE")
            @test first(findfirst("SmallPosBias", pr.html)) <
                  first(findfirst("BigNegBias", pr.html))
        end

        @testset "MincerZarnowitz efficiency line (no scatter, NaN)" begin
            mz = test_mincer_zarnowitz(actual, fc1)
            p = plot_result(mz)
            check_plot(p); assert_all_json_valid(p)
            @test occursin("45°", p.html) && occursin("Wald p", p.html)
            # No fabricated scatter points (C6): the data block is only the 2-point line grid.
            @test length(_ts_first_data_key(p.html, "eff")) == 2
            # NaN coefficient → null in the line data (Rule 4)
            mz_nan = _MEM.MincerZarnowitzResult{Float64}(NaN, mz.b, mz.se, mz.wald,
                mz.pvalue_wald, mz.fstat, mz.pvalue_f, mz.lags, mz.kernel, mz.T_obs)
            assert_nan_becomes_null(plot_result(mz_nan))
        end

        @testset "DM / ClarkWest dot-whisker" begin
            dm = test_diebold_mariano(actual .- fc1, actual .- fc2)
            check_plot(plot_result(dm)); assert_all_json_valid(plot_result(dm))
            cw = test_clark_west(actual .- fc1, actual .- fc2)
            check_plot(plot_result(cw))
        end

        @testset "ForecastCombination weights (negative-safe) + escaping" begin
            fcomb = combine_forecasts(actual, hcat(fc1, fc2);
                                      method=:granger_ramanathan,
                                      model_names=[HOSTILE_NAME, "M2"])
            p = plot_result(fcomb)
            check_plot(p); assert_all_json_valid(p); assert_escapes(p)
        end
    end

    @testset "MIDAS / Nonlinear / Nowcast Forecasts" begin
        rng = Xoshiro(9682)
        hist_u = cumsum(randn(rng, 24))
        qdates = ["$(2018 + (k - 1) ÷ 4)Q$(mod1(k, 4))" for k in 1:24]

        mfc = MIDASForecast{Float64}([1.0, 1.2, 1.3, 1.4], [0.7, 0.8, 0.9, 1.0],
                                     [1.3, 1.6, 1.7, 1.8], [0.15, 0.2, 0.2, 0.2], 4, 0.95)
        p_mfc = plot_result(mfc; history=hist_u, n_history=12, dates=qdates,
                            shade=[("2023Q1", "2024Q2")])
        _check_ts_svg(p_mfc; expect_single=true)
        @test occursin("2024Q1", p_mfc.html)
        @test occursin("var(--mem-forecast-tint)", p_mfc.html)

        # Direct h-step (1-element) MIDASForecast plots at x = fc.horizon (4), not x = 1 (#127)
        mfc_dir = MIDASForecast{Float64}([1.5], [1.2], [1.8], [0.15], 4, 0.95)
        p_mfc_dir = plot_result(mfc_dir)
        _check_ts_svg(p_mfc_dir; expect_single=true)
        @test occursin("\"x\":4", p_mfc_dir.html)
        @test !occursin("\"x\":1", p_mfc_dir.html)
        p_mfc_dir_h = plot_result(mfc_dir; history=hist_u, n_history=6, dates=qdates)
        _check_ts_svg(p_mfc_dir_h; expect_single=true)
        @test occursin("\"x\":4", p_mfc_dir_h.html) && occursin("2024Q4", p_mfc_dir_h.html)

        tfc = ThresholdForecast{Float64}([0.5, 0.7, 0.8], [0.2, 0.3, 0.3],
                                         [0.8, 1.1, 1.3], [0.15, 0.2, 0.25], 3, 0.90, 200)
        _check_ts_svg(plot_result(tfc; history=hist_u, n_history=10); expect_single=true)

        sfc = STARForecast{Float64}([0.4, 0.6, 0.7], [0.1, 0.2, 0.2],
                                    [0.7, 1.0, 1.2], [0.15, 0.2, 0.25], 3, 0.95, 200)
        _check_ts_svg(plot_result(sfc); expect_single=true)

        nfc_vec = NowcastForecast{Float64}([0.5, 0.6, 0.7], 3, 1, ["GDP"])
        _check_ts_svg(plot_result(nfc_vec; history=hist_u, n_history=8, dates=qdates);
                           expect_single=true)
        nfc_mat = NowcastForecast{Float64}(randn(rng, 4, 2), 4, nothing, ["GDP", HOSTILE_NAME])
        _check_ts_svg(plot_result(nfc_mat; vars=["GDP", HOSTILE_NAME]))
    end

    @testset "Wave 5B H3: plot_result(::NARDLModel) canonical horizon & strict kwarg guard" begin
        rng = Xoshiro(111206)
        x_n = cumsum(randn(rng, 100))
        y_n = 0.4 .* x_n .+ randn(rng, 100) .* 0.5
        m_n = estimate_nardl(y_n, reshape(x_n, :, 1); p=1, q=1)
        p_h = plot_result(m_n; horizon=8)
        check_plot(p_h); assert_all_json_valid(p_h)
        p_b = plot_result(m_n; horizon=6, bootstrap=true, n_boot=10, seed=42)
        check_plot(p_b)
        p_d = plot_result(m_n; view=:diagnostics, lags=8)
        check_plot(p_d)
        @test_throws ArgumentError plot_result(m_n; view=:multipliers, H=8)
        @test_throws ArgumentError plot_result(m_n; view=:multipliers, bogus_kw=123)
        @test_throws ArgumentError plot_result(m_n; view=:diagnostics, bogus_kw=123)
    end
end
