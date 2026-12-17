# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, Random, LinearAlgebra, MacroEconometricModels
isdefined(@__MODULE__, :check_plot) || include(joinpath(@__DIR__, "plot_test_helpers.jl"))

const _MEM = MacroEconometricModels

function _mv_extract_fan_block(html::AbstractString)
    anchor = "const fan ="
    r = findfirst(anchor, html)
    r === nothing && return nothing
    j = nextind(html, last(r))
    while j <= lastindex(html) && isspace(html[j]); j = nextind(html, j); end
    k = _tj_balance(html, j)
    k == 0 ? nothing : String(html[j:k])
end

function _mv_first_data_key(html::AbstractString, key::AbstractString)
    for (nm, lit) in extract_json_blocks(html)
        nm == "data" || continue
        val, _ = _tj_parse_value(lit, firstindex(lit))
        return Float64[Float64(o[key]) for o in val if o isa AbstractDict && haskey(o, key) && o[key] !== nothing]
    end
    return Float64[]
end

function _check_mv_svg(p::PlotOutput; expect_single::Bool=false)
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

# A 2-variable statistical-identification stack (directly constructed so NaN edge
# cases are controllable). `bad` injects a NaN into a data field per type.
function _laneD_ms(; K=2, Tt=5, nanprob=false, nantrans=false)
    B0 = [1.0 0.2; 0.3 1.0]; Q = Matrix(1.0I, 2, 2)
    rp = zeros(Tt, K)
    for t in 1:Tt
        v = abs.(randn(Xoshiro(t), K)) .+ 0.1
        rp[t, :] = v ./ sum(v)
    end
    nanprob && (rp[1, 1] = NaN)
    tm = K == 2 ? [0.8 0.2; 0.3 0.7] : (x = rand(Xoshiro(K), K, K); x ./ sum(x; dims=2))
    nantrans && (tm[1, 1] = NaN)
    _MEM.MarkovSwitchingSVARResult(B0, Q, [Matrix(1.0I, 2, 2), Matrix(2.0I, 2, 2)],
        [[1.0, 1.0], [1.5, 2.0]], rp, tm, -100.0, true, 5, K)
end

function _laneD_garch(; nanvar=false)
    B0 = [1.0 0.2; 0.3 1.0]; Q = Matrix(1.0I, 2, 2)
    cv = abs.(randn(Xoshiro(3), 6, 2)) .+ 0.2
    nanvar && (cv[2, 1] = NaN)
    _MEM.GARCHSVARResult(B0, Q, [0.1 0.2 0.7; 0.1 0.3 0.6], cv,
        randn(Xoshiro(4), 6, 2), -50.0, true, 3)
end

function _laneD_star()
    B0 = [1.0 0.2; 0.3 1.0]; Q = Matrix(1.0I, 2, 2)
    sv = collect(-2.0:0.5:2.0)
    gv = 1.0 ./ (1 .+ exp.(-2.5 .* (sv .- 0.1)))
    _MEM.SmoothTransitionSVARResult(B0, Q, [Matrix(1.0I, 2, 2)], [[1.0, 1.0]],
        2.5, 0.1, sv, gv, -60.0, true, 4)
end

_laneD_extvol() = _MEM.ExternalVolatilitySVARResult([1.0 0.2; 0.3 1.0], Matrix(1.0I, 2, 2),
    [Matrix(1.0I, 2, 2), Matrix(2.0I, 2, 2)], [[1.0, 1.0], [1.5, 2.0]],
    [[1, 2, 3], [4, 5, 6]], -70.0)

_laneD_ica() = _MEM.ICASVARResult([1.0 0.2; 0.3 1.0], [1.0 -0.2; -0.3 1.0],
    Matrix(1.0I, 2, 2), randn(Xoshiro(5), 6, 2), :fastica, true, 10, 0.5)

_laneD_ml() = _MEM.NonGaussianMLResult([1.0 0.2; 0.3 1.0], Matrix(1.0I, 2, 2),
    randn(Xoshiro(6), 6, 2), :t, -40.0, -55.0, Dict{Symbol,Any}(),
    Matrix(1.0I, 4, 4), [0.1 0.1; 0.1 0.1], true, 8, 90.0, 100.0)

@testset "Plotting — IRF / FEVD / HD" begin
    rng = Xoshiro(42)

    # =========================================================================
    # IRF dispatches
    # =========================================================================
    @testset "ImpulseResponse (VAR)" begin
        m = estimate_var(randn(rng, 100, 3), 2)
        r = irf(m, 10; ci_method=:bootstrap, n_boot=50)

        p = plot_result(r)
        check_plot(p); assert_all_json_valid(p)
        @test length(panel_titles(p.html)) == 9          # 3 vars × 3 shocks

        # Int + String selection resolve to the same single panel (C3).
        pI = plot_result(r; var=1, shock=1)
        pS = plot_result(r; var="y1", shock="y2")
        check_plot(pI); check_plot(pS)
        @test length(panel_titles(pI.html)) == 1
        @test panel_titles(plot_result(r; var=2, shock=2).html) ==
              panel_titles(plot_result(r; var="y2", shock="y2").html)

        # Bad selection → ArgumentError (Rule 3).
        @test_throws ArgumentError plot_result(r; var="nope")
        @test_throws ArgumentError plot_result(r; var=99)
        @test_throws ArgumentError plot_result(r; shock=99)

        # Title override.
        @test occursin("My Custom IRF", plot_result(r; title="My Custom IRF").html)

        # ci_method=:none path.
        check_plot(plot_result(irf(m, 10; ci_method=:none); var=1, shock=1))
    end

    @testset "BayesianImpulseResponse" begin
        post = estimate_bvar(randn(rng, 100, 3), 2; n_draws=100)
        r = irf(post, 10)
        p = plot_result(r)
        check_plot(p); assert_all_json_valid(p)
        @test occursin("Bayesian", p.html)
        check_plot(plot_result(r; var=1, shock=1))
    end

    @testset "LPImpulseResponse" begin
        lp = estimate_lp(randn(rng, 100, 3), 1, 10; lags=2)
        r = irf(lp)
        p = plot_result(r)
        check_plot(p); assert_all_json_valid(p)
        @test occursin("LP", p.html)
        check_plot(plot_result(r; var=1))
    end

    @testset "StructuralLP" begin
        slp = estimate_structural_lp(randn(rng, 100, 3), 10; method=:cholesky, lags=2)
        p = plot_result(slp)
        check_plot(p); assert_all_json_valid(p)
        @test occursin("Structural LP", p.html)
    end

    # =========================================================================
    # FEVD dispatches
    # =========================================================================
    @testset "FEVD (VAR)" begin
        m = estimate_var(randn(rng, 100, 3), 2)
        f = fevd(m, 10)
        p = plot_result(f)
        check_plot(p); assert_all_json_valid(p)
        @test occursin("FEVD", p.html) || occursin("Variance", p.html)
        # C3: select a variable by Int or by name, bounds-checked.
        check_plot(plot_result(f; var=1))
        @test length(panel_titles(plot_result(f; var=1).html)) == 1
        @test panel_titles(plot_result(f; var=2).html) ==
              panel_titles(plot_result(f; var=f.variables[2]).html)
        @test_throws ArgumentError plot_result(f; var="nope")
        @test_throws ArgumentError plot_result(f; var=99)
    end

    @testset "BayesianFEVD" begin
        post = estimate_bvar(randn(rng, 100, 3), 2; n_draws=100)
        f = fevd(post, 10)
        p = plot_result(f)
        check_plot(p); assert_all_json_valid(p)
        @test occursin("Bayesian", p.html)
    end

    @testset "LPFEVD" begin
        slp = estimate_structural_lp(randn(rng, 100, 3), 10; method=:cholesky, lags=2)
        f = fevd(slp, 10)
        p = plot_result(f)
        check_plot(p); assert_all_json_valid(p)
        # C3: Int or name selection, bounds-checked.
        @test length(panel_titles(plot_result(f; var=1).html)) == 1
        @test panel_titles(plot_result(f; var=1).html) ==
              panel_titles(plot_result(f; var=f.variables[1]).html)
        @test_throws ArgumentError plot_result(f; var="nope")
        @test_throws ArgumentError plot_result(f; var=99)
    end

    # =========================================================================
    # Historical decomposition
    # =========================================================================
    @testset "HistoricalDecomposition (VAR)" begin
        m = estimate_var(randn(rng, 100, 3), 2)
        hd_res = historical_decomposition(m, size(m.Y, 1) - m.p)
        p = plot_result(hd_res)
        check_plot(p); assert_all_json_valid(p)
        @test occursin("Historical Decomposition", p.html)
        check_plot(plot_result(hd_res; var=1))
    end

    @testset "BayesianHistoricalDecomposition" begin
        post = estimate_bvar(randn(rng, 100, 3), 2; n_draws=100)
        hd_res = historical_decomposition(post, 100 - 2)
        p = plot_result(hd_res)
        check_plot(p); assert_all_json_valid(p)
        @test occursin("Bayesian", p.html)
        # stacked view mirrors the frequentist exhibit (bars + actual line)
        ps = plot_result(hd_res; view=:stacked)
        check_plot(ps); assert_all_json_valid(ps)
        @test occursin("Shock Contributions", ps.html)
        @test occursin("Actual vs Decomposition", ps.html)
        @test_throws ArgumentError plot_result(hd_res; view=:bogus)
    end

    # =========================================================================
    # Edge-case battery (Rules 4/5) on directly-constructed result structs
    # =========================================================================
    @testset "NaN → null (IRF line + FEVD area)" begin
        H, n = 6, 2
        vals = randn(rng, H, n, n); vals[2, 1, 1] = NaN
        r = ImpulseResponse{Float64}(vals, zero(vals), zero(vals), H,
                                     ["y1", "y2"], ["y1", "y2"], :none)
        assert_nan_becomes_null(plot_result(r; var=1, shock=1))

        # proportions axis is (n_vars, n_shocks, H); plot var=1 draws props[1, :, :],
        # so the injected NaN must live on variable 1 to appear in the drawn area.
        props = fill(0.5, n, n, H); props[1, 1, 2] = NaN
        f = FEVD{Float64}(copy(props), props, ["y1", "y2"], ["y1", "y2"])
        assert_nan_becomes_null(plot_result(f; var=1))
    end

    @testset "escaping — hostile variable name round-trips (A7/A8)" begin
        m = estimate_var(randn(rng, 80, 2), 2; varnames=[HOSTILE_NAME, "y2"])
        assert_escapes(plot_result(irf(m, 6; ci_method=:none)))
        assert_escapes(plot_result(fevd(m, 6)))
        assert_escapes(plot_result(historical_decomposition(m, size(m.Y, 1) - m.p)))
    end
end

@testset "Plotting — Multivariate Diagnostics, Fans, LP & StatID SVAR" begin
    @testset "PLT-24 VAR/VECM Diagnostics" begin
        rng = Xoshiro(2403)
        @testset "VARModel / VECMModel (eq= selector)" begin
            Y = randn(rng, 120, 3)
            v = estimate_var(Y, 2)
            p = plot_result(v; view=:diagnostics)     # eq=nothing → first eq + C7 note
            check_plot(p); assert_all_json_valid(p)
            @test occursin("Showing 1 of 3 equations", p.html)   # cap note (C7)
            check_plot(plot_result(v; view=:diagnostics, eq="y2"))
            check_plot(plot_result(v; view=:diagnostics, eq=3))
            @test_throws ArgumentError plot_result(v; view=:diagnostics, eq=9)
            @test_throws ArgumentError plot_result(v; view=:bogus)

            Yv = cumsum(randn(rng, 120, 3); dims=1)
            vec_ = estimate_vecm(Yv, 2; rank=1)
            check_plot(plot_result(vec_; view=:diagnostics))
        end
    end

    @testset "PLT-28 Bayesian Nested Fans (BVAR)" begin
        rng = Xoshiro(2801)
        Y = randn(rng, 90, 3)
        post = estimate_bvar(Y, 2; n_draws=120)

        @testset "BayesianImpulseResponse → fan, all bands, stat, draws" begin
            r = irf(post, 8)
            p = plot_result(r)
            check_plot(p); assert_all_json_valid(p)
            @test occursin("Bayesian", p.html)                 # regression: title kept
            @test occursin("const fan", p.html)                # routed through fan renderer
            fanlit = _mv_extract_fan_block(p.html)
            @test fanlit !== nothing
            assert_strict_json(fanlit)
            @test count("lo_key", fanlit) >= 1                 # ≥1 nested band per pair

            @test_throws ArgumentError plot_result(r; stat=:bogus)

            # stat=:median vs :mean changes the central line (live kwarg C4)
            pmed = plot_result(r; var=1, shock=1, stat=:median)
            pmean = plot_result(r; var=1, shock=1, stat=:mean)
            med_vals = _mv_first_data_key(pmed.html, "med")
            mean_vals = _mv_first_data_key(pmean.html, "med")
            @test length(med_vals) > 0 && med_vals != mean_vals

            # draws overlay caps at ≤200 with a visible per-panel note
            pdr = plot_result(r; var=1, shock=1, draws=500)
            check_plot(pdr); assert_all_json_valid(pdr)
            @test series_count(pdr.html) <= 201                # central + ≤200 draws
            @test any(t -> occursin("draws", t), panel_titles(pdr.html))
        end

        @testset "BayesianFEVD / BayesianHistoricalDecomposition → fans" begin
            f = fevd(post, 8)
            pf = plot_result(f)
            check_plot(pf); assert_all_json_valid(pf)
            @test occursin("Bayesian", pf.html) && occursin("const fan", pf.html)
            @test_throws ArgumentError plot_result(f; stat=:bogus)

            hdr = historical_decomposition(post, size(Y, 1) - 2)
            ph = plot_result(hdr)
            check_plot(ph); assert_all_json_valid(ph)
            @test occursin("Bayesian", ph.html) && occursin("const fan", ph.html)
            @test_throws ArgumentError plot_result(hdr; stat=:bogus)
        end
    end

    @testset "PLT-38 StateLP & LP-family Delegation" begin
        rng = Xoshiro(3802)
        @testset "StateLPModel two-regime IRF" begin
            Yl = randn(rng, 150, 2); statev = cumsum(randn(rng, 150))
            slp = estimate_state_lp(Yl, 1, statev, 8; lags=2,
                                    varnames=[HOSTILE_NAME, "y2"])
            p = plot_result(slp)                        # regime=:both
            check_plot(p); assert_all_json_valid(p); assert_escapes(p)
            check_plot(plot_result(slp; regime=:recession, var=1))
            check_plot(plot_result(slp; regime=:expansion, var="y2"))
            @test_throws ArgumentError plot_result(slp; regime=:bogus)
            @test_throws ArgumentError plot_result(slp; var=9)
        end

        @testset "LP-family delegation (+ LP diagnostics)" begin
            Yl = randn(rng, 150, 2)
            lp = estimate_lp(Yl, 1, 8; lags=2)
            check_plot(plot_result(lp))                 # :irf → LPImpulseResponse plot
            check_plot(plot_result(lp; view=:diagnostics, horizon=3))
            @test_throws ArgumentError plot_result(lp; view=:bogus)

            Z = randn(rng, 150, 1)
            lpiv = estimate_lp_iv(Yl, 1, Z, 8; lags=2)
            check_plot(plot_result(lpiv))
            check_plot(plot_result(lpiv; view=:diagnostics))
            check_plot(plot_result(estimate_smooth_lp(Yl, 1, 8; lags=2)))
            trt = rand(rng, Bool, 150)
            check_plot(plot_result(estimate_propensity_lp(Yl, trt, randn(rng, 150, 1), 8; lags=2)))
        end
    end

    @testset "Bayesian & Quantile Macro" begin
        rng = Xoshiro(9681)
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
        p_tv_v = _check_mv_svg(plot_result(tvp))
        @test occursin("Stochastic Volatility", p_tv_v)
        p_tv_s = _check_mv_svg(plot_result(tvp; var="GDP", dates=["t$i" for i in 1:40]))
        @test occursin("t11", p_tv_s)
        _check_mv_svg(plot_result(tvp; view=:coefficients, var=HOSTILE_NAME, stat=:mean, draws=5))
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
        _check_mv_svg(plot_result(mf))
        _check_mv_svg(plot_result(mf; vars=["M_ind", HOSTILE_NAME],
                                       dates=["2020M$i" for i in 1:24], shade=[("2020M2", "2020M5")]))
        @test_throws ArgumentError plot_result(mf; stat=:bogus)

        mh = MinnesotaHyperparameters{Float64}(0.25, 1.1, 0.9, 1.0, 0.5)
        glp = GLPHyperparameters{Float64}(mh, -120.4, -122.1, true, false, 18, -130.0)
        p_glp = plot_result(glp)
        svg_glp = _check_mv_svg(p_glp; expect_single=true)
        @test occursin("const orientation = \"h\";", p_glp.html)
        @test occursin("log ML = -120.4", svg_glp)

        Y_qv = randn(rng, 80, 2)
        qv = estimate_qvar(Y_qv, 1, [0.25, 0.50, 0.75]; cov_type=:none, seed=11)
        _check_mv_svg(plot_result(qv))
        _check_mv_svg(plot_result(qv; eq=2, conf_level=0.90))

        X_qf = randn(rng, 60, 8)
        qf = estimate_qfavar(X_qf, [8], 1, 1, [0.25, 0.50, 0.75]; method=:two_step, seed=12)
        _check_mv_svg(plot_result(qf))
        _check_mv_svg(plot_result(qf; view=:coefficients))
        @test_throws ArgumentError plot_result(qf; view=:bogus)

        qvb = estimate_qfavar(X_qf, [8], 1, 1, [0.25, 0.50]; method=:vb,
                              vb_maxiter=15, n_draws=12, seed=13)
        _check_mv_svg(plot_result(qvb))
        _check_mv_svg(plot_result(qvb; view=:coefficients))
        @test_throws ArgumentError plot_result(qvb; view=:bogus)
    end

    @testset "PLT-32 statistical-identification SVAR" begin

        @testset "MarkovSwitching views + content" begin
            ms = _laneD_ms()
            for v in (:regimes, :B0, :transition)
                p = plot_result(ms; view=v)
                check_plot(p); assert_all_json_valid(p)
            end
            pr = plot_result(ms; view=:regimes)
            @test occursin("Regime Probabilities", pr.html)
            @test series_names(pr.html) == ["Regime 1", "Regime 2"]   # stacked-area layers
            @test_throws ArgumentError plot_result(ms; view=:bogus)
        end

        @testset "MarkovSwitching heatmap scales (signed vs nonneg)" begin
            ms = _laneD_ms()
            pB = plot_result(ms; view=:B0)
            @test occursin("interpolateRdBu", pB.html)          # B0 signed → diverging
            pT = plot_result(ms; view=:transition)
            @test occursin("interpolateBlues", pT.html)         # transition nonneg → sequential
            @test occursin("missing", pT.html)                  # heatmap color-scale legend
        end

        @testset "MarkovSwitching NaN → null (prob + transition)" begin
            assert_nan_becomes_null(plot_result(_laneD_ms(nanprob=true); view=:regimes))
            assert_nan_becomes_null(plot_result(_laneD_ms(nantrans=true); view=:transition))
        end

        @testset "GARCH-SVAR volatility / shocks" begin
            g = _laneD_garch()
            pv = plot_result(g; view=:volatility)
            check_plot(pv); assert_all_json_valid(pv)
            @test series_names(pv.html) == ["Shock 1", "Shock 2"]
            @test occursin("Conditional Variances", pv.html)
            ps = plot_result(g; view=:shocks)
            check_plot(ps)
            @test_throws ArgumentError plot_result(g; view=:bogus)
            assert_nan_becomes_null(plot_result(_laneD_garch(nanvar=true); view=:volatility))
        end

        @testset "SmoothTransition function + threshold vline + γ title" begin
            p = plot_result(_laneD_star())
            check_plot(p); assert_all_json_valid(p)
            @test occursin("Transition Function", p.html)
            @test occursin("γ = 2.5", p.html)                   # γ rounded via _fmt (C9)
            @test occursin("\"axis\":\"x\"", p.html)            # threshold vertical ref line
        end

        @testset "ExternalVolatility regime membership" begin
            p = plot_result(_laneD_extvol())
            check_plot(p); assert_all_json_valid(p)
            @test occursin("Regime Membership", p.html)
        end

        @testset "ICA views (mixing / unmixing / shocks) + method in title" begin
            ica = _laneD_ica()
            for v in (:mixing, :unmixing, :shocks)
                p = plot_result(ica; view=v)
                check_plot(p); assert_all_json_valid(p)
            end
            @test occursin("fastica", plot_result(ica; view=:mixing).html)
            @test occursin("interpolateRdBu", plot_result(ica; view=:mixing).html)  # B0 signed
            @test_throws ArgumentError plot_result(ica; view=:bogus)
        end

        @testset "NonGaussianML B0 + LR annotation" begin
            p = plot_result(_laneD_ml())
            check_plot(p); assert_all_json_valid(p)
            @test occursin("LR vs Gaussian = 30", p.html)       # 2*(-40 - -55) = 30, _fmt (C9)
            @test occursin("interpolateRdBu", p.html)
        end
    end

    @testset "Wave 5B E2: ImpulseResponse :identified_set honest title & note" begin
        vals = ones(8, 2, 1)
        ir_set = ImpulseResponse{Float64}(vals, vals .- 0.3, vals .+ 0.3, 8,
                                          ["GDP", "CPI"], ["MP"], :identified_set)
        p_set = plot_result(ir_set)
        check_plot(p_set)
        assert_all_json_valid(p_set)
        @test occursin("Impulse Response Functions (Identified-Set Rotation Bands)", p_set.html)
        @test !occursin("identified_set CI", p_set.html)
        @test occursin("Rotation quantiles at OLS point estimate; no sampling uncertainty.", p_set.html)
    end
end
