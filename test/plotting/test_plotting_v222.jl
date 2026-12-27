# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, Random, LinearAlgebra, Statistics, Distributions, DataFrames
using MacroEconometricModels
const _MEM222 = MacroEconometricModels

isdefined(@__MODULE__, :check_plot) ||
    include(joinpath(@__DIR__, "plot_test_helpers.jl"))

function _v222_svg_ok(p::PlotOutput)
    for th in (:default, :dark)
        svg = render_svg(p; theme=th)
        @test occursin("<svg", svg)
        @test occursin("</svg>", svg)
        @test !occursin("var(--mem-", svg)
        @test !occursin("<script", svg)
        @test !occursin(r"\bNaN\b", svg)
    end
end

function _v222_first_series_vals(html::AbstractString, key::String)
    for (nm, lit) in extract_json_blocks(html)
        if nm == "data"
            parsed = assert_strict_json(lit)
            if parsed isa AbstractVector && !isempty(parsed) && parsed[1] isa AbstractDict &&
               haskey(parsed[1], key)
                return Float64[row[key] === nothing ? NaN : Float64(row[key]) for row in parsed]
            end
        end
    end
    return Float64[]
end

@testset "v2.2.2 Plotting Remediation Suite (#1161)" begin
    rng = Xoshiro(22201)

    # Shared compact fixtures
    Y_var = randn(rng, 45, 2)
    vm = estimate_var(Y_var, 1; varnames=["y1", "y2"])
    io_w = load_example(:wiot)
    X_cs = hcat(ones(40), randn(rng, 40, 3))
    y_cs = X_cs * [1.0, 0.5, -0.3, 0.2] .+ 0.2 .* randn(rng, 40)
    reg_m = estimate_reg(y_cs, X_cs; varnames=["const", "x1", "x2", "x3"])
    yb = Int.(X_cs * [0.2, 0.8, -0.5, 0.3] .+ randn(rng, 40) .> 0)
    logit_m = estimate_logit(yb, X_cs[:, 2:4]; varnames=["x1", "x2", "x3"])
    probit_m = estimate_probit(yb, X_cs[:, 2:4]; varnames=["x1", "x2", "x3"])
    cs_d = CrossSectionData(hcat(y_cs, X_cs[:, 2:4]); varnames=["y", "x1", "x2", "x3"])

    # 1. save_path::SubString widening (EMP-088, EMP-109, EMP-124, EMP-147)
    @testset "save_path accepts SubString{String} across dispatches" begin
        adf_r = ADFResult(-3.5, 0.01, 1, :constant, Dict(1 => -3.5, 5 => -2.9, 10 => -2.6), 40)
        proxy_r = ProxySVARResult{Float64}(
            [1.0 0.0; 0.0 1.4], [1.0 0.2; 0.3 1.4], 1, 18.0, 0.7,
            ["z1"], ["y1", "y2"], ["Demand", "MonPolicy"], true)
        mktempdir() do dir
            targets = [
                ("adf", () -> adf_r, NamedTuple()),
                ("io", () -> io_multipliers(io_w), NamedTuple()),
                ("reg", () -> reg_m, NamedTuple()),
                ("logit", () -> logit_m, NamedTuple()),
                ("probit", () -> probit_m, NamedTuple()),
                ("proxy", () -> proxy_r, NamedTuple()),
                ("bin", () -> cs_d, (view=:binscatter, x=:x1, y=:y, controls=3:4)),
            ]
            for (tag, mk, kw) in targets
                full = joinpath(dir, "x_$(tag).html")
                sub = SubString(full, 1)
                p = plot_result(mk(); kw..., save_path=sub)
                @test p isa PlotOutput
                @test isfile(full)
                @test startswith(lstrip(read(full, String)), "<!DOCTYPE html>")
            end
        end
    end

    # 2. Selector widening: Symbol, SubString, AbstractVector (EMP-079, EMP-124)
    @testset "Selector widening (Symbol, SubString, AbstractVector)" begin
        irf_r = irf(vm, 6)
        fevd_r = fevd(vm, 6)
        hd_r = historical_decomposition(vm, 15)
        @test length(panel_titles(plot_result(irf_r; var=:y1, shock=:y2).html)) == 1
        @test length(panel_titles(plot_result(irf_r; var=SubString("y1", 1), shock=SubString("y2", 1)).html)) == 1
        @test length(panel_titles(plot_result(fevd_r; var=:y2).html)) == 1
        pt_hd = panel_titles(plot_result(hd_r; var=:y1).html)
        @test length(pt_hd) == 2 && all(t -> occursin("y1", t), pt_hd)

        # Binscatter with UnitRange controls (EMP-124)
        p_bs = plot_result(cs_d; view=:binscatter, x=:x1, y=:y, controls=3:4)
        check_plot(p_bs); assert_all_json_valid(p_bs)
        @test occursin("controls: x2, x3", p_bs.html)

        # PVARModel Symbol selectors (EMP-079)
        N, Tt = 8, 12
        dm = zeros(N * Tt, 2)
        for i in 1:N
            off = (i - 1) * Tt
            for t in 2:Tt
                dm[off + t, :] = 0.3 .* dm[off + t - 1, :] .+ 0.2 .* randn(rng, 2)
            end
        end
        df_p = DataFrame(dm, ["y1", "y2"])
        df_p.id = repeat(1:N, inner=Tt)
        df_p.time = repeat(1:Tt, outer=N)
        pvar_m = estimate_pvar_feols(xtset(df_p, :id, :time), 1)
        for vw in (:oirf, :girf)
            p_pv = plot_result(pvar_m; view=vw, horizon=4, var=:y1, shock=:y2)
            check_plot(p_pv); assert_all_json_valid(p_pv)
            @test length(panel_titles(p_pv.html)) == 1
        end
        p_pvf = plot_result(pvar_m; view=:fevd, horizon=4, var=:y2)
        check_plot(p_pvf); assert_all_json_valid(p_pvf)
        @test length(panel_titles(p_pvf.html)) == 1
    end

    # 3. BayesianImpulseResponse weighted mean & honest label (EMP-082)
    @testset "BayesianImpulseResponse weighted mean & no-draws label (EMP-082)" begin
        H = 4
        qmat = zeros(H, 1, 1, 3)
        qmat[:, 1, 1, 1] .= 1.0
        qmat[:, 1, 1, 2] .= 2.5
        qmat[:, 1, 1, 3] .= 10.0
        pe = fill(2.5, H, 1, 1)
        draws = zeros(2, H, 1, 1)
        draws[1, :, 1, 1] .= 1.0
        draws[2, :, 1, 1] .= 10.0
        w = [0.9, 0.1]
        birf_w = BayesianImpulseResponse{Float64}(
            qmat, pe, H, ["y1"], ["s1"], [0.16, 0.5, 0.84], draws, 2, 2, 0, w, [1, 2])
        p_w = plot_result(birf_w; stat=:mean)
        check_plot(p_w); assert_all_json_valid(p_w)
        vals_w = _v222_first_series_vals(p_w.html, "med")
        @test length(vals_w) == H
        @test all(v -> isapprox(v, 1.9; atol=1e-10), vals_w)
        @test occursin("Mean", p_w.html)

        birf_nodraw = BayesianImpulseResponse{Float64}(
            qmat, pe, H, ["y1"], ["s1"], [0.16, 0.5, 0.84], nothing, 2, 2, 0, nothing, nothing)
        p_nd = plot_result(birf_nodraw; stat=:mean)
        check_plot(p_nd); assert_all_json_valid(p_nd)
        vals_nd = _v222_first_series_vals(p_nd.html, "med")
        @test all(v -> isapprox(v, 2.5; atol=1e-10), vals_nd)
        @test occursin("Median", p_nd.html)
        @test occursin("draws unavailable", p_nd.html)
    end

    # 4. ProxySVARResult :impact column selection (EMP-088)
    @testset "ProxySVARResult :impact picks identified column (EMP-088)" begin
        # Unit-effect scaled column 2 with custom names lacking "Proxy"
        pr1 = ProxySVARResult{Float64}(
            [1.0 0.0; 0.0 1.4], [0.5 0.1; 0.2 1.0], 1, 22.0, 0.8,
            ["z1"], ["y1", "y2"], ["Demand", "MonPolicy"], true)
        p1 = plot_result(pr1; view=:impact)
        check_plot(p1); assert_all_json_valid(p1)
        @test occursin("MonPolicy", p1.html)
        @test !occursin("Demand", p1.html)

        # Unit-sd orthogonal Q with default "Unidentified" prefix on col 1
        pr2 = ProxySVARResult{Float64}(
            [1.0 0.0; 0.0 1.0], [0.5 0.1; 0.2 1.0], 1, 22.0, 0.8,
            ["z1"], ["y1", "y2"], ["Unidentified 1", "MonPolicy"], true)
        p2 = plot_result(pr2; view=:impact)
        check_plot(p2); assert_all_json_valid(p2)
        @test occursin("MonPolicy", p2.html)
        @test !occursin("Unidentified 1", p2.html)
    end

    # 5. NowcastResult 5-lag Mariano-Murasawa contributions (EMP-099)
    @testset "NowcastResult contributions include all 5 MM lags (EMP-099)" begin
        Y_nc = randn(rng, 36, 5)
        for t in 1:36
            t % 3 != 0 && (Y_nc[t, 5] = NaN)
        end
        dfm = estimate_nowcast_dfm(Y_nc, 4, 1; r=1, p=1, max_iter=20)
        nr = nowcast(dfm; target_var=5)
        p_c = plot_result(nr; view=:contributions)
        check_plot(p_c); assert_all_json_valid(p_c)
        # Recompute exact 5-lag MM contribution at quarter-end
        y_t = ((dfm.data .- dfm.Mx') ./ dfm.Wx')'
        x_sm, _, _, _ = _MEM222._kalman_smoother_missing(
            y_t, dfm.A, dfm.C, dfm.Q, dfm.R, dfm.Z_0, dfm.V_0)
        x_now = x_sm[:, end]
        full_mm = sum(dfm.C[5, k + 1] * x_now[k + 1] * dfm.Wx[5] for k in 0:4)
        k0_only = dfm.C[5, 1] * x_now[1] * dfm.Wx[5]
        # Extract Nowcast bar value for block 1
        found = NaN
        for (nm, lit) in extract_json_blocks(p_c.html)
            if nm == "data"
                parsed = assert_strict_json(lit)
                for row in parsed
                    if row["x"] == "Nowcast"
                        found = Float64(row["g1"])
                    end
                end
            end
        end
        @test isfinite(found)
        @test isapprox(found, full_mm; atol=1e-10)
        @test abs(found - k0_only) > 1e-8 || abs(full_mm - k0_only) <= 1e-8
    end

    # 6. NowcastForecast single-varname, SelectionResult, RegDiagnosticResult (EMP-101, 115, 116)
    @testset "NowcastForecast / SelectionResult / RegDiagnosticResult" begin
        nfc = NowcastForecast{Float64}([0.5, 0.6, 0.7], 3, 2, ["GDP"], nothing, Monthly)
        p_nf = plot_result(nfc)
        check_plot(p_nf); assert_all_json_valid(p_nf)
        @test occursin("GDP", p_nf.html)
        @test !occursin("Variable 2", p_nf.html)

        sel_1 = SelectionResult{Float64}(
            :best_subset, :bic, [1, 2], [1], ["const", "x1", "x2"],
            [(:best_subset, 1, 12.5)], [[1, 2]], nothing, nothing, nothing, reg_m, 3)
        p_s1 = plot_result(sel_1)
        check_plot(p_s1); assert_all_json_valid(p_s1)
        @test occursin("BIC", p_s1.html)
        @test !occursin("PVALUE", p_s1.html)
        @test occursin("Subset size", p_s1.html)

        sel_2 = SelectionResult{Float64}(
            :best_subset, :aic, [1, 2], [1], ["const", "x1", "x2"],
            [(:best_subset, 0, 15.0), (:best_subset, 1, 11.2), (:best_subset, 2, 10.8)],
            [[1, 2]], nothing, nothing, nothing, reg_m, 3)
        p_s2 = plot_result(sel_2)
        check_plot(p_s2); assert_all_json_valid(p_s2)
        @test occursin("AIC", p_s2.html)
        @test occursin("Subset size", p_s2.html)

        rd_f = RegDiagnosticResult{Float64}("Ramsey RESET", "Linear", 3.2, 0.04, (2, 30),
                                            nothing, nothing, nothing, 0.12, 36)
        p_rdf = plot_result(rd_f)
        check_plot(p_rdf); assert_all_json_valid(p_rdf)
        @test occursin("\"F\"", p_rdf.html)
        @test !occursin("χ²", p_rdf.html)

        rd_bg = RegDiagnosticResult{Float64}("Breusch-Godfrey", "No AR", 4.1, 0.13, 2,
                                             2.0, 0.15, (2, 30), 0.10, 36)
        p_rdbg = plot_result(rd_bg)
        check_plot(p_rdbg); assert_all_json_valid(p_rdbg)
        @test occursin("χ²", p_rdbg.html)
        @test occursin("\"F\"", p_rdbg.html)
    end

    # 7. MultinomialMarginalEffects & OddsRatio IRR (EMP-122, EMP-123, EMP-129)
    @testset "MultinomialMarginalEffects Category 1 + conf_level & OddsRatio IRR" begin
        eff = [-0.20 0.05 0.15; 0.10 -0.04 -0.06]
        se = [0.05 0.02 0.04; 0.03 0.02 0.03]
        me = MultinomialMarginalEffects{Float64}(eff, se, ["x1", "x2"], ["1", "2", "3"], 0.95)
        p_me = plot_result(me)
        check_plot(p_me); assert_all_json_valid(p_me)
        @test length(panel_titles(p_me.html)) == 3
        @test !occursin("(vs 1)", p_me.html)
        @test occursin("95% CI", p_me.html)

        p_c1 = plot_result(me; category="1")
        check_plot(p_c1); assert_all_json_valid(p_c1)
        @test length(panel_titles(p_c1.html)) == 1
        @test occursin("Pr(y = 1)", p_c1.html)
        @test length(panel_titles(plot_result(me; category=1).html)) == 1
        # Check exact 95% CI width on x1 in category 1
        z95 = quantile(Normal(), 0.975)
        lo_vals = _v222_first_series_vals(p_c1.html, "ci_lo")
        hi_vals = _v222_first_series_vals(p_c1.html, "ci_hi")
        @test isapprox(hi_vals[1] - lo_vals[1], 2 * z95 * se[1, 1]; atol=1e-8)

        irr = OddsRatio{Float64}([1.2, 0.85], [0.1, 0.08], [1.05, 0.72], [1.38, 1.00],
                                 ["x1", "x2"], 0.90, "Incidence Rate Ratios", "IRR")
        p_irr = plot_result(irr)
        check_plot(p_irr); assert_all_json_valid(p_irr)
        @test occursin("Incidence rate ratio (log scale)", p_irr.html)

        or_obj = OddsRatio{Float64}([1.2, 0.85], [0.1, 0.08], [1.05, 0.72], [1.38, 1.00],
                                    ["x1", "x2"], 0.90, "Odds Ratios", "Odds Ratio")
        p_or = plot_result(or_obj)
        check_plot(p_or); assert_all_json_valid(p_or)
        @test occursin("Odds ratio (log scale)", p_or.html)
    end

    # 8. Docstring alpha/view parity (EMP-088, EMP-131, EMP-142)
    @testset "Docstring parity: no stale level=5, :default, or :densities" begin
        adf_r = ADFResult(-3.5, 0.01, 1, :constant, Dict(1 => -3.5, 5 => -2.9, 10 => -2.6), 40)
        @test_throws MethodError plot_result(adf_r; level=5)
        check_plot(plot_result(adf_r; alpha=0.05))
        doc_txt = string(@doc(plot_result))
        @test !occursin("level=5", doc_txt)
        @test !occursin("view=:default, level=0.68", doc_txt)
        @test !occursin(":densities", doc_txt)
    end

    # 9. All 39 newly added plot_result dispatches + render_svg :default/:dark
    @testset "New plot_result dispatches (39 types) + SVG light/dark" begin
        # Forecasts & nowcast models
        ssf = StateSpaceForecast{Float64}(
            fill(1.0, 4, 2), fill(0.1, 4, 2), fill(0.8, 4, 2), fill(1.2, 4, 2),
            fill(0.5, 4, 2), zeros(2, 2, 4), zeros(2, 2, 4), 4, 0.95, nothing)
        cov3 = zeros(2, 2, 4)
        for h_i in 1:4
            cov3[:, :, h_i] = [1.0 + 0.1 * h_i 0.2; 0.2 0.8 + 0.05 * h_i]
        end
        mgf = MGARCHForecast{Float64}(cov3, 4, :dcc, 2, nothing)
        gmf = GARCHMIDASForecast{Float64}([1.1, 1.2, 1.3], [1.0, 1.0, 1.0], [1.1, 1.2, 1.3], 3, nothing)
        msf = MSForecast{Float64}([0.5, 0.6, 0.7], [0.2, 0.2, 0.2], [0.8, 1.0, 1.2],
                                  [0.15, 0.2, 0.25], [0.7 0.3; 0.6 0.4; 0.5 0.5], 3, 0.90, 50, nothing, nothing)
        Y_m = randn(rng, 24, 3); Y_m[end, end] = NaN
        nc_dfm = estimate_nowcast_dfm(Y_m, 2, 1; r=1, p=1, max_iter=10)
        nc_bvar = estimate_nowcast_bvar(Y_m, 2, 1; lags=1, max_iter=10)
        nc_br = estimate_nowcast_bridge(Y_m, 2, 1)

        # Tests
        hlt = HansenLinearityTest{Float64}(8.2, 9.1, 0.03, 0.02, 0.5, 20, 0.15, 10, nothing)
        slt = STARLinearityTest{Float64}(6.4, 0.04, 2.2, 0.05, 3)
        fer = ForecastEncompassingResult{Float64}(0.7, 0.3, 0.1, 3.0, 0.003, 2, :bartlett, 50)
        idr = IdentifiabilityTestResult{Float64}(:kurtosis_rank, 12.3, 0.01, true, Dict{Symbol,Any}())
        mop = MontielOleaPfluegerF{Float64}(14.2, 23.1, 0.10, true, 2, 4, 16.5)
        art = AndersonRubinTest{Float64}([0.5], 3.1, 0.08, 1, 30, :F, :hc1, ["x1"])
        dfg = DFGLSResult{Float64}(-2.4, 0.03, 4.1, 0.04, -10.2, -2.2, 0.22, 4.0, 1, :constant,
                          Dict(1 => -2.57, 5 => -1.94, 10 => -1.62),
                          Dict(1 => 1.99, 5 => 3.26, 10 => 4.48),
                          Dict{Symbol,Dict{Int,Float64}}(), 50)
        lmur = LMUnitRootResult{Float64}(-4.1, 0.04, 1, [25], [0.5], 1, :constant,
                                         Dict(1 => -4.5, 5 => -3.9, 10 => -3.6), 50, nothing)
        edf = EDFTestResult{Float64}(:ad, :normal, :estimated, 0.85, 0.81, 0.03, 50, [0.0, 1.0],
                                    Dict(1 => 1.03, 5 => 0.75, 10 => 0.63), "Case 3")
        cor_r = CorTestResult{Float64}(:pearson, 0.62, 5.1, 0.001, 40, 38.0, 0.38, 0.78, false, "", 0.95)
        bwn = BartlettWhiteNoiseResult{Float64}(0.75, 0.62, 60)
        ft = FisherTestResult{Float64}(0.28, 0.04, 0.5, 60)
        dh = DumitrescuHurlinResult{Float64}(2.1, 1.8, 0.07, 1.5, 0.13, [1.8, 2.4], 1, 2, 40, 0, 0, 1, NaN, :x, :y)
        fj = FisherJohansenResult{Float64}([0, 1], [30.0, 8.0], [0.002, 0.35], [22.0, 8.0], [0.01, 0.35],
                                          [0.01 0.02; 0.3 0.4], [0.02 0.03; 0.3 0.4], :chi2, :constant, 1, 1, 2, 2)
        llc = LLCResult{Float64}(-2.1, 0.02, -1.5, -0.1, 1.0, -0.5, 0.8, 20.0, [1, 1], :constant, 40, 2)
        purs = PanelUnitRootSummary(nothing, nothing, nothing, llc, nothing, nothing, nothing, nothing, String[])
        nr_m = NormalityTestResult{Float64}(:jb, 5.2, 0.07, 2, 2, 50, nothing, nothing)
        ns = NormalityTestSuite{Float64}([nr_m], randn(rng, 50, 2), 2, 50)
        abar = ArellanoBondARTestResult{Float64}(-2.3, 0.021, 1)
        sb = SignBiasTestResult{Float64}(0.1, 0.8, 0.4, -1.2, 0.2, 0.5, 0.6, 3.4, 0.33, 3)
        nyb = NyblomTestResult{Float64}([0.2, 0.6], 0.9, 2, 0.47, 0.75, ["omega", "alpha"])
        disp = DispersionTest{Float64}((alpha=0.2, se=0.1, t_stat=2.0, p_value=0.05),
                                       (alpha=0.1, se=0.1, t_stat=1.0, p_value=0.32), 60)
        brt = BrantTestResult{Float64}(4.5, 0.10, 2, [2.1, 2.4], [0.3 0.2; 0.4 0.1])
        hiia = HausmanIIAResult{Float64}(3.1, 0.21, 2, 3)
        hjt = HansenJTestResult{Float64}(2.4, 0.30, 2, false, "ok")
        gph = GPHResult{Float64}(0.25, 0.12, 2.08, 0.04, 15, 100, 0)
        lwr = LocalWhittleResult{Float64}(0.22, 0.10, 2.20, 0.03, 15, 100, 0.5)
        hlr = HallinLiskaResult{Float64}(1, [2, 1, 1], [0.5, 1.0, 1.5], [0.2, 0.0, 0.1], (0.8, 1.6), 0.1, [2 1; 1 1], :IC1)
        bnq = BaiNgQResult{Float64}(1, 2, [0.8, 0.2], [0.9, 0.5], 0.3, 3)
        awr = AmengualWatsonResult(1, 2, 2, 3, 2)

        # IO & counterfactual
        gsh = GhoshModel{Float64}(fill(0.1, size(io_w.Z)), Matrix{Float64}(I, size(io_w.Z)) .+ 0.05, copy(io_w.x), io_w)
        fpr = FootprintResult{Float64}([1.0 2.0; 0.5 1.5], [1.2 1.8; 0.8 1.2], ["CO2", "NOx"], "Env")
        th = zeros(5, 2, 2)
        for h_i in 1:5
            th[h_i, :, :] = 0.5^(h_i - 1) .* [1.0 0.2; 0.1 0.8]
        end
        wdr = zeros(5, 2, 2, 10)
        for d in 1:10
            wdr[:, :, :, d] = th .+ 0.05 .* randn(rng, 5, 2, 2)
        end
        wold = WoldRepresentation{Float64}(th, Matrix{Float64}(I, 2, 2), ["y1", "y2"], wdr)

        objs = Any[
            ssf, mgf, gmf, msf, nc_dfm, nc_bvar, nc_br,
            hlt, slt, fer, idr, mop, art, dfg, lmur, edf, cor_r, bwn, ft, dh, fj,
            purs, ns, abar, sb, nyb, disp, brt, hiia, hjt, gph, lwr, hlr, bnq, awr,
            io_w, gsh, fpr, wold,
        ]
        for obj in objs
            p = plot_result(obj)
            check_plot(p)
            assert_all_json_valid(p)
            _v222_svg_ok(p)
        end

        # View dispatches & ArgumentError guards
        check_plot(plot_result(msf; view=:regimes))
        check_plot(plot_result(msf; view=:both))
        @test_throws ArgumentError plot_result(msf; view=:bogus)
        check_plot(plot_result(mgf; view=:correlations))
        @test_throws ArgumentError plot_result(mgf; view=:bogus)
        check_plot(plot_result(io_w; view=:output))
        @test_throws ArgumentError plot_result(io_w; view=:bogus)
        check_plot(plot_result(fpr; view=:by_fd))
        @test_throws ArgumentError plot_result(fpr; view=:bogus)

        # Two-sided Arellano-Bond AR(1) rejection check for positive z
        ab_pos = ArellanoBondARTestResult{Float64}(3.0, 2 * ccdf(Normal(), 3.0), 1)
        @test occursin("reject H₀", plot_result(ab_pos; alpha=0.05).html)
    end
end
