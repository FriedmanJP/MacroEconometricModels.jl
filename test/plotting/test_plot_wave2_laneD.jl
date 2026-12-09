# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# =============================================================================
# Wave-2 Lane D plotting tests: PLT-32 (non-Gaussian / heteroskedastic SVAR),
# PLT-33 (DSGE extras — PF path / smoother / GMM estimation / Bayesian sim),
# PLT-36 (micro / panel / LDV coefficient forest plots). Uses the shared
# assertions in plot_test_helpers.jl (Testing Rules 1-7): check_plot,
# assert_all_json_valid, assert_escapes, assert_nan_becomes_null,
# series_count/series_names, panel_titles, HOSTILE_NAME.
# =============================================================================

using Test, Random, DataFrames, LinearAlgebra, Distributions

# Self-bootstrap the shared helpers when run standalone.
if !isdefined(@__MODULE__, :check_plot)
    include(joinpath(@__DIR__, "plot_test_helpers.jl"))
end

const _MEM = MacroEconometricModels

# -----------------------------------------------------------------------------
# Fixture builders
# -----------------------------------------------------------------------------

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
    tm = K == 2 ? [0.8 0.2; 0.3 0.7] : (x = rand(K, K); x ./ sum(x; dims=2))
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

# Directly-constructed DSGE fixtures.
function _laneD_spec(varnames::Vector{Symbol}, ss::Vector{Float64})
    n = length(varnames)
    eqs = Expr[:($(v)[t] = $(v)[t]) for v in varnames]
    _MEM._CompiledSpec{Float64}(varnames, [:e], Symbol[], Dict{Symbol,Float64}(),
        eqs, Function[identity for _ in 1:n], 0, Int[], ss)
end

function _laneD_pf(; nvar=2, nanpath=false)
    varnames = [Symbol("v$i") for i in 1:nvar]
    ss = Float64.(1:nvar)
    spec = _laneD_spec(varnames, ss)
    path = zeros(4, nvar)
    for j in 1:nvar, t in 1:4
        path[t, j] = ss[j] + 0.1 * sin(t + j)
    end
    nanpath && (path[2, 1] = NaN)
    _MEM.PerfectForesightPath(path, path .- ss', true, 7, spec)
end

function _laneD_ks(; ns=2, Tn=6, nancov=false)
    states = randn(Xoshiro(7), ns, Tn)
    covs = zeros(ns, ns, Tn)
    for t in 1:Tn
        covs[:, :, t] = Matrix(0.5I, ns, ns)
    end
    nancov && (states[1, 2] = NaN)
    _MEM.KalmanSmootherResult(states, covs, randn(Xoshiro(8), ns, Tn),
        states, covs, states, covs, -123.0)
end

# DSGEEstimation needs a real solution object for its Union-typed field.
function _laneD_est(; hostile=false)
    econ = @model PlotLaneDAR1 begin
        @parameters rho = 0.5
        @variables y
        @shocks eps
        @equations begin
            y[t] = rho * y[t-1] + eps[t]
        end
    end
    sol = solve(econ)
    names = hostile ? [Symbol(HOSTILE_NAME), :beta] : [:rho, :beta]
    _MEM.DSGEEstimation{Float64}([0.5, 0.9], [0.01 0.0; 0.0 0.02], names,
        :euler_gmm, 3.2, 0.35, sol, true, sol.spec)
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

# =============================================================================
@testset "Wave-2 Lane D — statid SVAR / DSGE extras / micro coef" begin

    # =========================================================================
    # PLT-32 — non-Gaussian / heteroskedastic SVAR
    # =========================================================================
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

    # =========================================================================
    # PLT-33 — DSGE additions
    # =========================================================================
    @testset "PLT-33 DSGE extras" begin

        @testset "PerfectForesightPath levels/deviations + SS ref + var select" begin
            pf = _laneD_pf(nvar=3)
            pl = plot_result(pf; view=:levels)
            check_plot(pl); assert_all_json_valid(pl)
            @test length(panel_titles(pl.html)) == 3            # one panel per variable
            @test occursin("Transition Path (levels)", pl.html)
            @test occursin("\"axis\":\"y\"", pl.html)           # steady-state ref line
            pd = plot_result(pf; view=:deviations)
            check_plot(pd)
            @test occursin("deviations from SS", pd.html)
            # var selection Int + String
            @test length(panel_titles(plot_result(pf; var=1).html)) == 1
            @test length(panel_titles(plot_result(pf; var="v2").html)) == 1
            @test_throws ArgumentError plot_result(pf; var="nope")
            @test_throws ArgumentError plot_result(pf; var=99)
            @test_throws ArgumentError plot_result(pf; view=:bad)
            assert_nan_becomes_null(plot_result(_laneD_pf(nanpath=true); view=:levels))
        end

        @testset "PerfectForesightPath panel cap (C7)" begin
            pf = _laneD_pf(nvar=4)
            p = plot_result(pf; max_panels=2)
            @test length(panel_titles(p.html)) == 2
            @test occursin("Showing 2 of 4 variables", p.html)  # cap note visible
        end

        @testset "KalmanSmoother states + band + required var_labels" begin
            ks = _laneD_ks(ns=2, Tn=6)
            p = plot_result(ks; var_labels=["a", "b"])
            check_plot(p); assert_all_json_valid(p)
            @test length(panel_titles(p.html)) == 2
            @test occursin("Smoothed States", p.html)
            @test occursin("\"lo_key\":\"lo\"", p.html)          # ±1.96 s.e. band
            # observed overlay
            po = plot_result(ks; var_labels=["a", "b"], data=randn(Xoshiro(1), 6, 2))
            @test occursin("Observed", po.html)
            # required + validated kwargs
            @test_throws ArgumentError plot_result(ks)                       # missing var_labels
            @test_throws ArgumentError plot_result(ks; var_labels=["a"])     # wrong length
            @test_throws ArgumentError plot_result(ks; var_labels=["a", "b"], data=randn(3, 3))
            # var selection
            @test length(panel_titles(plot_result(ks; var_labels=["a", "b"], var="b").html)) == 1
            assert_nan_becomes_null(plot_result(_laneD_ks(nancov=true); var_labels=["a", "b"]))
        end

        @testset "DSGEEstimation parameter coef plot + J-test note" begin
            est = _laneD_est()
            p = plot_result(est)
            check_plot(p); assert_all_json_valid(p)
            @test occursin("Estimated Parameters", p.html)
            @test occursin("J = 3.2", p.html)                    # J-stat rounded (C9)
            @test occursin("p = 0.35", p.html)                   # J p-value
            # hostile param name survives every sink
            assert_escapes(plot_result(_laneD_est(hostile=true)))
        end
        # NOTE: BayesianDSGESimulation is plotted by the bayesfan.jl dispatch (PLT-28);
        # its authoritative test lives in the Lane E file (test_plot_wave2_laneE.jl).

        @testset "DeterminacyMap heatmap (T268)" begin
            nk = @model PlotLaneDNK begin
                @parameters begin
                    β = 0.99
                    σ_c = 1.0
                    κ = 0.3
                    φ_π = 1.5
                    φ_y = 0.5
                    ρ_d = 0.8
                    σ_d = 0.01
                end
                @variables y, π, R, d
                @shocks ε_d
                @equations begin
                    y[t] = y[t+1] - (1 / σ_c) * (R[t] - π[t+1]) + d[t]
                    R[t] = φ_π * π[t] + φ_y * y[t]
                    π[t] = β * π[t+1] + κ * y[t]
                    d[t] = ρ_d * d[t-1] + σ_d * ε_d[t]
                end
            end
            nk = compute_steady_state(nk)

            # 2-D map: both axes labelled, both regions present, fixed colour domain.
            m2 = determinacy_region(nk; params=(:φ_π, :φ_y),
                                    grids=(range(0.0, 2.0; length=6),
                                           range(0.0, 3.0; length=5)))
            p = plot_result(m2)
            check_plot(p); assert_all_json_valid(p)
            @test length(panel_titles(p.html)) == 1
            @test occursin("Determinacy Region", p.html)
            @test occursin("φ_π", p.html) && occursin("φ_y", p.html)
            # Domain is PINNED to [-1, 1] so colours mean the same across maps, rather than
            # rescaling to whatever regions this particular sweep happens to contain.
            @test occursin("[-1.0, 1.0]", p.html)
            @test occursin("determinate", p.html)

            # 1-D map renders as a single row; title override honoured.
            m1 = determinacy_region(nk; params=:φ_π, grids=range(0.0, 3.0; length=9))
            p1 = plot_result(m1; title="Taylor principle")
            check_plot(p1); assert_all_json_valid(p1)
            @test occursin("Taylor principle", p1.html)

            # Failed grid points serialize as JSON null (grey "Missing" cell), never as a
            # fourth region code and never as NaN.
            rbc = @model PlotLaneDRBC begin
                @parameters begin
                    β = 0.99
                    α = 0.36
                    δ = 0.025
                    ρ = 0.95
                    σ = 0.01
                end
                @variables k, c, z
                @shocks ε
                @equations begin
                    z[t] = ρ * z[t-1] + σ * ε[t]
                    k[t] = exp(z[t]) * k[t-1]^α + (1 - δ) * k[t-1] - c[t]
                    1 / c[t] = β * (1 / c[t+1]) * (α * exp(z[t+1]) * k[t]^(α - 1) + 1 - δ)
                end
            end
            rbc = compute_steady_state(rbc)
            mf = determinacy_region(rbc; params=:α, grids=[-0.5, 0.36, 1.5])
            @test any(==(-2), mf.verdict)                        # the premise
            pf = plot_result(mf)
            check_plot(pf); assert_all_json_valid(pf)
            assert_nan_becomes_null(pf)          # failed cell -> JSON null, never a bare NaN
            # and never leaks the internal -2 sentinel into the data literal
            for (_, lit) in extract_json_blocks(pf.html)
                @test !occursin(r"\"v\"\s*:\s*-2", lit)
            end

            # save_path writes a standalone document
            mktempdir() do dir
                f = joinpath(dir, "dm.html")
                plot_result(m2; save_path=f)
                @test startswith(read(f, String), "<!DOCTYPE html>")
            end
        end
    end

    # =========================================================================
    # PLT-36 — micro / panel / LDV coefficient plots
    # =========================================================================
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
            rng2 = Xoshiro(31)
            Np, Tt = 8, 10
            dfi = DataFrame(id=repeat(1:Np, inner=Tt), time=repeat(1:Tt, outer=Np))
            dfi.x1 = randn(rng2, Np * Tt); dfi.z = randn(rng2, Np * Tt)
            dfi.x2 = 0.7 .* dfi.z .+ randn(rng2, Np * Tt)
            dfi.y = 0.5 .* dfi.x1 .+ 0.4 .* dfi.x2 .+ randn(rng2, Np * Tt)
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
end
