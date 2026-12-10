# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using MacroEconometricModels, Test, LinearAlgebra, Statistics, Random, DataFrames
import Tables

const M = MacroEconometricModels

function _capture_report(xs...)
    buf = IOBuffer()
    for x in xs
        try
            report(buf, x)
        catch e
            e isa MethodError || rethrow()
            show(buf, MIME("text/plain"), x)
        end
    end
    return String(take!(buf))
end

@testset "Summary Tables — LP, Panel, Nowcast, SVAR & Structural" begin
    @testset "long_table() and report() for LPImpulseResponse" begin
        rng = Xoshiro(7121)  # DGP-01: explicit rng
        Y_lp = randn(rng, 100, 3)
        lp_m = estimate_lp(Y_lp, 1, 8)
        lp_irf_r = irf(lp_m)
        df = long_table(lp_irf_r)
        @test nrow(df) == (lp_irf_r.horizon + 1) * length(lp_irf_r.response_vars)
        @test Tables.istable(lp_irf_r)
        io = IOBuffer()
        report(io, lp_irf_r)
        output = String(take!(io))
        @test occursin("LP Impulse Response", output)
    end


    # =================================================================
    # report() for LP variants
    # =================================================================
    @testset "report() for LP variants" begin
        rng = Xoshiro(7127)  # DGP-01: explicit rng
        Y = randn(rng, 100, 3)

        # LPIVModel
        Z = randn(rng, 100, 1)
        lp_iv = estimate_lp_iv(Y, 1, Z, 8; lags=2)
        redirect_stdout(devnull) do
            report(lp_iv)
        end
        @test true

        # SmoothLPModel
        slp = estimate_smooth_lp(Y, 1, 8; lags=2, degree=3, n_knots=3)
        redirect_stdout(devnull) do
            report(slp)
        end
        @test true

        # StateLPModel
        state_var = Y[:, 2]
        state_lp = estimate_state_lp(Y, 1, state_var, 8; lags=2)
        redirect_stdout(devnull) do
            report(state_lp)
        end
        @test true

        # PropensityLPModel
        treatment = Float64.(randn(rng, 100) .> 0)
        covariates = randn(rng, 100, 2)
        prop_lp = estimate_propensity_lp(Y, treatment, covariates, 8)
        redirect_stdout(devnull) do
            report(prop_lp)
        end
        @test true
    end

    # =================================================================
    # report() for StructuralLP, LPForecast, LPFEVD
    # =================================================================
    @testset "show/report for StructuralLP, LPForecast, LPFEVD" begin
        rng = Xoshiro(7128)  # DGP-01: explicit rng
        Y = randn(rng, 100, 3)
        slp = estimate_structural_lp(Y, 8; method=:cholesky, lags=2)
        # StructuralLP has show() but no report() — use show() directly
        io = IOBuffer()
        show(io, slp)
        @test length(String(take!(io))) > 0

        lp = estimate_lp(Y, 1, 8; lags=2)
        shock_path = zeros(8); shock_path[1] = 1.0
        lp_fc = forecast(lp, shock_path)
        redirect_stdout(devnull) do
            report(lp_fc)
        end
        @test true

        lp_f = fevd(slp, 8; n_boot=0)
        # LPFEVD has show() but no report() — use show() directly
        io = IOBuffer()
        show(io, lp_f)
        @test length(String(take!(io))) > 0
    end

    # =================================================================
    # show() for LP model types
    # =================================================================
    @testset "show() for LP model types" begin
        rng = Xoshiro(7129)  # DGP-01: explicit rng
        Y = randn(rng, 100, 3)

        # LPModel
        lp = estimate_lp(Y, 1, 8; lags=2)
        io = IOBuffer()
        show(io, lp)
        out = String(take!(io))
        @test occursin("Local Projection", out)
        @test occursin("Newey-West", out) || occursin("Jordà", out)

        # LPIVModel
        Z = randn(rng, 100, 1)
        lp_iv = estimate_lp_iv(Y, 1, Z, 8; lags=2)
        io = IOBuffer()
        show(io, lp_iv)
        out = String(take!(io))
        @test occursin("LP-IV", out) || occursin("Stock", out)

        # SmoothLPModel
        slp = estimate_smooth_lp(Y, 1, 8; lags=2, degree=3, n_knots=3)
        io = IOBuffer()
        show(io, slp)
        out = String(take!(io))
        @test occursin("Smooth LP", out) || occursin("Barnichon", out)

        # StateLPModel
        state_var = Y[:, 2]
        state_lp = estimate_state_lp(Y, 1, state_var, 8; lags=2)
        io = IOBuffer()
        show(io, state_lp)
        out = String(take!(io))
        @test occursin("State-Dependent", out) || occursin("Auerbach", out)

        # PropensityLPModel
        treatment = Float64.(randn(rng, 100) .> 0)
        covariates = randn(rng, 100, 2)
        prop_lp = estimate_propensity_lp(Y, treatment, covariates, 8)
        io = IOBuffer()
        show(io, prop_lp)
        out = String(take!(io))
        @test occursin("Propensity", out) || occursin("Angrist", out)
    end

    # =================================================================
    # show() for supporting types
    # =================================================================
    @testset "show() for supporting types" begin
        rng = Xoshiro(7130)  # DGP-01: explicit rng
        # ZeroRestriction
        zr = ZeroRestriction(1, 2, 0)
        io = IOBuffer()
        show(io, zr)
        out = String(take!(io))
        @test occursin("ZeroRestriction", out)

        # SignRestriction
        sr = SignRestriction(1, 1, 0, 1)
        io = IOBuffer()
        show(io, sr)
        out = String(take!(io))
        @test occursin("SignRestriction", out)
        @test occursin("+", out)

        # SignRestriction negative
        sr_neg = SignRestriction(1, 1, 0, -1)
        io = IOBuffer()
        show(io, sr_neg)
        out = String(take!(io))
        @test occursin("-", out)

        # SVARRestrictions
        restrictions = SVARRestrictions(
            [zr], [sr], 3, 3
        )
        io = IOBuffer()
        show(io, restrictions)
        out = String(take!(io))
        @test occursin("SVAR Restrictions", out)

        # NeweyWestEstimator (positional args: bandwidth, kernel, prewhiten)
        nw = NeweyWestEstimator(0, :bartlett, false)
        io = IOBuffer()
        show(io, nw)
        out = String(take!(io))
        @test occursin("NeweyWest", out)
        @test occursin("automatic", out)

        # WhiteEstimator
        we = WhiteEstimator()
        io = IOBuffer()
        show(io, we)
        out = String(take!(io))
        @test occursin("White", out)

        # DriscollKraayEstimator (positional args: bandwidth, kernel)
        dk = DriscollKraayEstimator(5, :bartlett)
        io = IOBuffer()
        show(io, dk)
        out = String(take!(io))
        @test occursin("DriscollKraay", out)
        @test occursin("5", out)

        # GMMWeighting (positional args: method, max_iter, tol)
        gw = GMMWeighting{Float64}(:two_step, 100, 1e-6)
        io = IOBuffer()
        show(io, gw)
        out = String(take!(io))
        @test occursin("GMMWeighting", out)
        @test occursin("two_step", out)
    end

    # =================================================================
    # show() for BSplineBasis, StateTransition, PropensityScoreConfig
    # =================================================================
    @testset "show() for BSplineBasis, StateTransition, PropensityScoreConfig" begin
        rng = Xoshiro(7131)  # DGP-01: explicit rng
        Y = randn(rng, 100, 3)

        # BSplineBasis - from smooth LP
        slp = estimate_smooth_lp(Y, 1, 8; lags=2, degree=3, n_knots=3)
        io = IOBuffer()
        show(io, slp.spline_basis)
        out = String(take!(io))
        @test occursin("B-Spline", out)

        # StateTransition - from state LP
        state_var = Y[:, 2]
        state_lp = estimate_state_lp(Y, 1, state_var, 8; lags=2)
        io = IOBuffer()
        show(io, state_lp.state)
        out = String(take!(io))
        @test occursin("State Transition", out)

        # PropensityScoreConfig - from propensity LP
        treatment = Float64.(randn(rng, 100) .> 0)
        covariates = randn(rng, 100, 2)
        prop_lp = estimate_propensity_lp(Y, treatment, covariates, 8)
        io = IOBuffer()
        show(io, prop_lp.config)
        out = String(take!(io))
        @test occursin("Propensity Score", out)
    end


    # =================================================================
    # Nowcast show() and report()
    # =================================================================
    @testset "Nowcast show() and report()" begin
        rng = Xoshiro(7134)  # DGP-01: explicit rng
        nM = 4; nQ = 1
        Y_nc = randn(rng, 100, nM + nQ)
        Y_nc[end, end] = NaN

        # NowcastDFM show
        dfm = estimate_nowcast_dfm(Y_nc, nM, nQ; r=2, p=1)
        io = IOBuffer()
        show(io, dfm)
        out = String(take!(io))
        @test occursin("DFM", out) || occursin("Dynamic Factor", out)

        # NowcastResult show
        nr = nowcast(dfm)
        io = IOBuffer()
        show(io, nr)
        out = String(take!(io))
        @test occursin("Nowcast", out)

        # report() for nowcast model and result
        redirect_stdout(devnull) do
            report(dfm)
            report(nr)
        end
        @test true

        # NowcastNews show
        X_old = randn(rng, 100, 5)
        X_old[end, end] = NaN
        X_new = copy(X_old)
        X_new[end, end] = 0.5
        dfm2 = estimate_nowcast_dfm(X_old, 4, 1; r=2, p=1)
        nn = nowcast_news(dfm2, X_old, X_new, 5)
        io = IOBuffer()
        show(io, nn)
        out = String(take!(io))
        @test occursin("News", out) || occursin("Revision", out)
        redirect_stdout(devnull) do
            report(nn)
        end
        @test true
    end

    # =================================================================
    # show(), report(), and long_table() for StructuralLP
    # =================================================================
    @testset "show(), report(), and long_table() for StructuralLP" begin
        rng = Xoshiro(7135)  # DGP-01: explicit rng
        Y = randn(rng, 100, 3)
        slp = estimate_structural_lp(Y, 8; method=:cholesky, lags=2)
        io = IOBuffer()
        show(io, slp)
        out = String(take!(io))
        @test occursin("Structural Local Projections", out) || occursin("Structural LP", out)

        io = IOBuffer()
        report(io, slp)
        out = String(take!(io))
        @test length(out) > 0
        @test Tables.istable(slp)
        @test nrow(long_table(slp)) > 0
    end

    # =================================================================
    # show(), report(), and long_table() for LPForecast
    # =================================================================
    @testset "show(), report(), and long_table() for LPForecast" begin
        rng = Xoshiro(7136)  # DGP-01: explicit rng
        Y = randn(rng, 100, 3)
        lp = estimate_lp(Y, 1, 8; lags=2)
        shock_path = zeros(8); shock_path[1] = 1.0
        fc = forecast(lp, shock_path)
        io = IOBuffer()
        show(io, fc)
        out = String(take!(io))
        @test occursin("LP Forecast", out)

        io = IOBuffer()
        report(io, fc)
        out = String(take!(io))
        @test length(out) > 0
        @test Tables.istable(fc)
        @test nrow(long_table(fc)) > 0
    end

    # =================================================================
    # show(), report(), and long_table() for LPFEVD
    # =================================================================
    @testset "show(), report(), and long_table() for LPFEVD" begin
        rng = Xoshiro(7137)  # DGP-01: explicit rng
        Y = randn(rng, 100, 3)
        slp = estimate_structural_lp(Y, 8; method=:cholesky, lags=2)
        f = fevd(slp, 8; n_boot=0)
        io = IOBuffer()
        show(io, f)
        out = String(take!(io))
        @test occursin("LP-FEVD", out) || occursin("Gorodnichenko", out)

        io = IOBuffer()
        report(io, f)
        out = String(take!(io))
        @test length(out) > 0
        @test nrow(long_table(f)) > 0

        f2 = fevd(slp, 8; n_boot=20)
        io = IOBuffer()
        report(io, f2)
        out = String(take!(io))
        @test length(out) > 0
        @test nrow(long_table(f2)) > 0
    end

    # =================================================================
    # show() for AriasSVARResult and UhligSVARResult
    # =================================================================
    @testset "show() for AriasSVARResult and UhligSVARResult" begin
        rng = Xoshiro(7138)  # DGP-01: explicit rng
        Y = randn(rng, 100, 3)
        m = estimate_var(Y, 2)

        # Uhlig
        restrictions = SVARRestrictions(
            [ZeroRestriction(1, 2, 0)],
            [SignRestriction(1, 1, 0, 1)],
            3, 3
        )
        uhlig_r = identify_uhlig(m, restrictions, 10)
        io = IOBuffer()
        show(io, uhlig_r)
        out = String(take!(io))
        @test occursin("Mountford-Uhlig", out) || occursin("Uhlig", out)

        # Arias
        restrictions2 = SVARRestrictions(
            ZeroRestriction[],
            [SignRestriction(1, 1, 0, 1)],
            3, 3
        )
        arias_r = identify_arias(m, restrictions2, 10; n_draws=20)
        io = IOBuffer()
        show(io, arias_r)
        out = String(take!(io))
        @test occursin("Arias", out)
    end

    # =================================================================
    # long_table() for BayesianFEVD
    # =================================================================
    @testset "long_table() for BayesianFEVD" begin
        rng = Xoshiro(7139)  # DGP-01: explicit rng
        H, n = 8, 2
        nq = 3
        quantiles_arr = abs.(randn(rng, n, n, H, nq))
        mean_arr = abs.(randn(rng, n, n, H))
        vars = ["Var 1", "Var 2"]
        shocks = ["Shock 1", "Shock 2"]
        q_levels = [0.16, 0.5, 0.84]
        bfevd = BayesianFEVD{Float64}(quantiles_arr, mean_arr, H, vars, shocks, q_levels, 0, 0, 0)

        df = long_table(bfevd)
        @test nrow(df) == H * n * n
        @test :lower in propertynames(df) && :upper in propertynames(df)
    end

    @testset "report() for PVAR types" begin
        rng = Xoshiro(7140)  # DGP-01: explicit rng
        df = DataFrame(
            id = repeat(1:10, inner=20),
            time = repeat(1:20, outer=10),
            y1 = randn(rng, 200),
            y2 = randn(rng, 200)
        )
        pd = xtset(df, :id, :time)
        pvar = estimate_pvar(pd, 1)
        redirect_stdout(devnull) do
            report(pvar)
            report(check_stability(pvar))
        end
        @test true
    end

    @testset "report() for DiD types" begin
        rng = Xoshiro(7141)  # DGP-01: explicit rng
        n_units, n_periods = 40, 10
        df = DataFrame(
            unit = repeat(1:n_units, inner=n_periods),
            time = repeat(1:n_periods, outer=n_units),
            y = randn(rng, n_units * n_periods),
            treat = repeat(vcat(zeros(Int, n_units÷2), ones(Int, n_units÷2)), inner=n_periods) .*
                    repeat(vcat(zeros(Int, n_periods÷2), ones(Int, n_periods÷2)), outer=n_units)
        )
        pd = xtset(df, :unit, :time)
        did = estimate_did(pd, :y, :treat)
        redirect_stdout(devnull) do
            report(did)
        end
        @test true
    end

    @testset "SID-24 refs and SignIdentifiedSet report" begin
        rng = Xoshiro(753)
        m = estimate_var(randn(rng, 150, 2), 1)
        chk(irf) = irf[1, 1, 1] > 0
        buf = IOBuffer()
        report(buf, identify_sign(m, chk, 5; store_all=true, max_draws=200, rng=Xoshiro(753)))
        txt = String(take!(buf))
        @test occursin("Accepted", txt) || occursin("sign", lowercase(txt))
        rfast = sprint(io -> refs(io, identify_fastica(m; rng=rng); format=:text))
        @test occursin("Hyvärinen", rfast) || occursin("Hyvarinen", rfast)
        @test !occursin("Lanne, Meitz", rfast)
        rjade = sprint(io -> refs(io, identify_jade(m); format=:text))
        @test occursin("Cardoso", rjade)
        @test !isempty(sprint(io -> refs(io, :garch; format=:text)))
    end

    @testset "SID-24 statistical report ends with B₀ _coef_table" begin
        rng = Xoshiro(753)
        m = estimate_var(randn(rng, 120, 2), 1)
        statistical = (
            identify_fastica(m; rng=rng),
            identify_student_t(m; max_iter=40),
            identify_gmm_moments(m; moments=:coskewness, n_starts=1,
                                 rng=Xoshiro(753)),
        )
        for r in statistical
            @test hasmethod(report, Tuple{IO, typeof(r)})
            txt = sprint(report, r)
            @test occursin("Structural Impact Matrix", txt)
            @test occursin("Std.Err.", txt)
            @test occursin("B₀", txt) || occursin("B0", txt)
            last_title = findlast("Structural Impact Matrix", txt)
            @test last_title !== nothing
            @test last_title.start > 1   # spec table precedes the B₀ coef table
        end
        # Heteroskedastic family: dummy with SEs so z/p populate when present.
        B0 = [1.0 0.2; 0.1 1.0]
        se = [0.05 0.04; 0.03 0.06]
        I2 = Matrix{Float64}(I, 2, 2)
        ms = MarkovSwitchingSVARResult{Float64}(
            B0, I2, [I2, 2 .* I2], [[1.0, 1.0], [2.0, 0.5]],
            fill(0.5, 8, 2), [0.9 0.1; 0.1 0.9], -10.0, true, 3, 2,
            se, Matrix{Float64}(I, 3, 3), 0.8, randn(rng, 8, 2), ["Shock 1", "Shock 2"])
        txt_ms = sprint(report, ms)
        @test occursin("Structural Impact Matrix (B₀)", txt_ms)
        @test occursin("Std.Err.", txt_ms)
        @test findlast("Structural Impact Matrix", txt_ms).start >
              findfirst("Markov-Switching", txt_ms).start
    end

    @testset "RPT-05 tri-backend display & invariants (#975)" begin
        rng = Xoshiro(97501)

        # KhanThomasSteadyState: Converged printed ONCE as Yes/No
        fs = khan_thomas_example(; n_k=10, n_eps=2)
        kt_ss = khan_thomas_steady_state(fs; max_iter=8, tol=1e-3, vfi_tol=1e-4, vfi_max_iter=40)
        for be in (:text, :latex, :html)
            s = with_display_backend(be) do
                sprint(report, kt_ss)
            end
            @test length(collect(eachmatch(r"\bConverged\b", s))) == 1
            @test occursin(r"Converged.*?(?:Yes|No)"s, s)
            @test !occursin("═", s)
            @test !occursin(r"\b(?:true|false)\b", s)
            @test !occursin(r"\.\d{8,}", s)
            be === :latex && @test occursin("\\begin{tabular}", s)
            be === :html && @test occursin("<table", s)
        end

        # IntermediarySteadyState
        isys = IntermediarySystem(; n_min=0.08, n_max=6.0, n_n=15, n_xi=2)
        iss = intermediary_steady_state(isys; tol=5e-3, max_iter=10, pe_max_iter=60, pe_tol=1e-4)
        for be in (:text, :latex, :html)
            s = with_display_backend(be) do
                sprint(report, iss)
            end
            @test occursin(r"Converged.*?(?:Yes|No)"s, s)
            @test !occursin("═", s)
            @test !occursin(r"\b(?:true|false)\b", s)
            @test !occursin(r"\.\d{8,}", s)
            be === :latex && @test occursin("\\begin{tabular}", s)
            be === :html && @test occursin("<table", s)
        end

        # KalmanSmootherResult
        ks = KalmanSmootherResult(
            randn(rng, 2, 10), zeros(2, 2, 10), randn(rng, 1, 10),
            randn(rng, 2, 10), zeros(2, 2, 10), randn(rng, 2, 10), zeros(2, 2, 10),
            -42.12345678901234)
        for be in (:text, :latex, :html)
            s = with_display_backend(be) do
                sprint(show, ks)
            end
            @test occursin("Kalman Smoother Result", s)
            @test !occursin("═", s)
            @test !occursin(r"\b(?:true|false)\b", s)
            @test !occursin(r"\.\d{8,}", s)
            be === :latex && @test occursin("\\begin{tabular}", s)
            be === :html && @test occursin("<table", s)
        end

        # StateSpaceModel (fitted + unfitted)
        ssm = estimate_local_level(load_example(:nile))
        ssm_spec = StateSpaceModel(reshape([1.0], 1, 1), reshape([1.0], 1, 1),
                                   reshape([1.0], 1, 1), reshape([1.0], 1, 1))
        for obj in (ssm, ssm_spec), be in (:text, :latex, :html)
            s = with_display_backend(be) do
                sprint(report, obj)
            end
            @test !occursin("═", s)
            @test !occursin(r"\b(?:true|false)\b", s)
            @test !occursin(r"\.\d{8,}", s)
            be === :latex && @test occursin("\\begin{tabular}", s)
            be === :html && @test occursin("<table", s)
        end

        # BayesianDSGESimulation
        pe = reshape(collect(1.0:12.0), 4, 3)
        bsim = MacroEconometricModels.BayesianDSGESimulation{Float64}(
            cat(pe .- 1, pe, pe .+ 1; dims=3), pe, 4,
            ["y", "pi", "r"], [0.16, 0.5, 0.84], zeros(10, 4, 3))
        for be in (:text, :latex, :html)
            s = with_display_backend(be) do
                sprint(show, bsim)
            end
            @test !occursin("═", s)
            @test !occursin(r"\b(?:true|false)\b", s)
            @test !occursin(r"\.\d{8,}", s)
            be === :latex && @test occursin("\\begin{tabular}", s)
            be === :html && @test occursin("<table", s)
        end

        # SVARRestrictions & SignIdentifiedSet
        restr = SVARRestrictions([ZeroRestriction(1, 2, 0)], [SignRestriction(1, 1, 0, 1)], 2, 2)
        restr_empty = SVARRestrictions(2)
        m_var = estimate_var(randn(rng, 100, 2), 1)
        sis = identify_sign(m_var, ir -> ir[1, 1, 1] > 0, 4; store_all=true, max_draws=50, rng=rng)
        for obj in (restr, restr_empty, sis), be in (:text, :latex, :html)
            s = with_display_backend(be) do
                sprint(show, obj)
            end
            @test !occursin("═", s)
            @test !occursin(r"\b(?:true|false)\b", s)
            @test !occursin(r"\.\d{8,}", s)
            be === :latex && @test occursin("\\begin{tabular}", s)
            be === :html && @test occursin("<table", s)
        end

        # PanelUnitRootSummary
        pur = panel_unit_root_summary(randn(rng, 50, 12); r=1)
        for be in (:text, :latex, :html)
            s = with_display_backend(be) do
                sprint(show, pur)
            end
            @test occursin("Panel Unit Root Test Battery", s)
            @test !occursin("═", s)
            be === :latex && @test occursin("\\begin{tabular}", s)
            be === :html && @test occursin("<table", s)
        end
    end

    @testset "API-06 (#1028): IRF, Forecast & Counterfactual Reporting Contract" begin
        rng = Xoshiro(10282)
        # 3. 0-based IRF horizons in long_table
        Y = randn(rng, 100, 2)
        m_var = estimate_var(Y, 1)
        ir = irf(m_var, 6)
        @test Set(long_table(ir).horizon) == Set(0:5)
        birf = BayesianImpulseResponse{Float64}(
            zeros(6, 2, 2, 3), zeros(6, 2, 2), 6,
            ["y1", "y2"], ["s1", "s2"], [0.16, 0.5, 0.84], nothing, 0, 0, 0,
        )
        @test Set(long_table(birf).horizon) == Set(0:5)

        # 4. AbstractForecastResult point_estimate / has_uncertainty / uncertainty_bounds
        fc_v = forecast(m_var, 4)
        @test MacroEconometricModels.point_estimate(fc_v) == fc_v.forecast
        @test MacroEconometricModels.has_uncertainty(fc_v) isa Bool
        if MacroEconometricModels.has_uncertainty(fc_v)
            b = MacroEconometricModels.uncertainty_bounds(fc_v)
            @test b !== nothing && b[1] == fc_v.ci_lower && b[2] == fc_v.ci_upper
        end

        # 5. Counterfactual report(io, x; repro=true) + point_estimate/has_uncertainty/uncertainty_bounds
        H = 6
        ce = PolicyCausalEffects(outcomes=[:u], instruments=[:r],
                                 Theta_x=[randn(rng, H, 2)], Theta_z=[randn(rng, H, 2)])
        bp = MacroEconometricModels.BaselinePath{Float64}([:u], [:r], [randn(rng, H)], [zeros(H)],
                                                          nothing, nothing, H, "base")
        rule = inflation_target_rule(H; pi_var=:u, outcomes=[:u], instruments=[:r])
        pc = MacroEconometricModels._suppress_warnings() do
            counterfactual_rule(bp, ce, rule)
        end
        io_pc = IOBuffer()
        @test report(io_pc, pc; repro=true) === nothing
        @test !isempty(String(take!(io_pc)))
        for obj in (ce, bp, pc)
            @test MacroEconometricModels.point_estimate(obj) !== nothing
            @test MacroEconometricModels.has_uncertainty(obj) == false
            @test MacroEconometricModels.uncertainty_bounds(obj) === nothing
        end
    end

    @testset "summary.jl — report(LP variants)" begin
        rng = Random.Xoshiro(9032)
        Y = randn(rng, 100, 3)
        lp = estimate_lp(Y, 1, 8; lags=2)
        @test !isempty(_capture_report(lp))
    end

    @testset "summary.jl — report(DSGESolution)" begin
        spec = @model DispCovMod1 begin
            @parameters rho = 0.9
            @variables y
            @shocks e
            @equations begin
                y[t] = rho * y[t-1] + e[t]
            end
        end
        spec = compute_steady_state(spec)
        sol = solve(spec; method=:gensys)
        @test !isempty(_capture_report(sol, spec))
    end

    @testset "summary.jl — report(DSGEEstimation)" begin
        spec = @model DispCovMod2 begin
            @parameters rho = 0.9
            @variables y
            @shocks e
            @equations begin
                y[t] = rho * y[t-1] + e[t]
            end
        end
        spec = compute_steady_state(spec)
        sol = solve(spec; method=:gensys)
        T_sim = 100
        rng = Random.Xoshiro(9044)
        sim_data = M.simulate(sol, T_sim; rng=rng)
        Y_obs = sim_data[:, 1:1]

        est = M.estimate_dsge(spec, Y_obs, [:rho];
            method=:euler_gmm, weighting=:identity)
        @test !isempty(_capture_report(est))
    end
end
